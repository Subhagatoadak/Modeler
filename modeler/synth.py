"""Synthetic training data.

Two ways to make data:
1. **AI generation** (runs inside the app): a generator model - Gemini or any OpenAI-compatible endpoint (a local
   server or a RunPod pod) - writes examples in batches. Modes: instructions, Q&A grounded in a knowledge dataset,
   multi-turn chats, classification examples, preference pairs (for DPO), augmenting an existing dataset, or a
   custom schema. Topics are expanded first for diversity; outputs are validated, cleaned and de-duplicated.
2. **Code generators**: a Python `generate(ctx)` function the user writes (or asks the AI to write). Runs on this
   machine with `uv`, or on a RunPod GPU (e.g. bulk generation with vLLM). `ctx.llm()` calls an endpoint if set.
"""

from __future__ import annotations

import json
import random
import re
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from . import datasets as ds
from . import gemini, helper
from .quantize import UV_PY

MODES = {
    "instructions": "Instruction → response pairs on a topic (chat fine-tuning)",
    "knowledge_qa": "Questions and answers grounded in a knowledge dataset (teach facts from your documents)",
    "multiturn": "Multi-turn conversations (chat fine-tuning)",
    "classification": "Labelled texts for a classifier (Train → neural network head)",
    "preference": "Prompt + chosen + rejected answers (DPO preference tuning)",
    "augment": "New variations of an existing dataset's examples",
    "custom": "Your own schema and instructions",
}
DEFAULTS = {"count": 200, "per_call": 5, "temperature": 0.9, "workers": 3, "language": "English", "max_tokens": 4096}

SYSTEM = """You generate high-quality, diverse, realistic training data for fine-tuning language models.
Return ONLY a JSON object of the form {"items": [...]} - no prose, no markdown fences.
Every item must follow the schema exactly. Vary phrasing, length, difficulty and perspective; avoid near-duplicates,
placeholders like "[Your Name]", and meta-commentary about being an AI. Write in {language}."""


class SynthError(ValueError):
    pass


# ------------------------------------------------------------------ talking to the generator model
def llm(state, provider: str, system: str, user: str, *, temperature: float = 0.9, max_tokens: int = 4096,
        json_mode: bool = True) -> str:
    if provider == "gemini":
        for attempt in range(4):
            try:
                return gemini.chat(state.settings.get("gemini_api_key"), [{"role": "user", "content": user}],
                                   state.settings.get("gemini_model"), system=system, json_mode=json_mode,
                                   temperature=temperature, max_tokens=max_tokens)
            except gemini.GeminiError as exc:
                if "429" in str(exc) and attempt < 3:
                    time.sleep(4 * (attempt + 1))
                    continue
                raise SynthError(str(exc))
    ep = helper._endpoint(state, provider)
    headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
    body = {"model": ep.model or "default", "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    try:
        r = httpx.post(f"{ep.base_url}/chat/completions", json=body, headers=headers, timeout=300)
    except httpx.HTTPError as exc:
        raise SynthError(f"{ep.name} did not answer: {exc}")
    if r.status_code != 200:
        raise SynthError(f"{ep.name}: HTTP {r.status_code} {r.text[:200]}")
    return r.json()["choices"][0]["message"]["content"] or ""


def parse_items(text: str) -> list:
    """{"items": [...]} or a bare list, tolerant of fences / prose around the JSON."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    cands = [t]
    for rx in (r"\{.*\}", r"\[.*\]"):
        m = re.search(rx, t, re.S)
        if m:
            cands.append(m.group(0))
    for cand in cands:
        try:
            v = json.loads(cand)
        except ValueError:
            continue
        if isinstance(v, dict):
            v = v.get("items") or v.get("data") or v.get("examples") or next((x for x in v.values() if isinstance(x, list)), [])
        if isinstance(v, list):
            return v
    return []


# ------------------------------------------------------------------ prompts and validation per mode
def _schema(mode: str, cfg: dict) -> str:
    if mode in ("instructions", "knowledge_qa"):
        return '{"instruction": string (the user request), "response": string (an excellent answer)}'
    if mode == "multiturn":
        return ('{"messages": [{"role": "user"|"assistant", "content": string}, ...]} '
                f'with {cfg.get("turns", 3)} user turns, alternating, starting with user and ending with assistant')
    if mode == "classification":
        return '{"text": string, "label": one of ' + json.dumps(cfg.get("labels") or []) + "}"
    if mode == "preference":
        return ('{"prompt": string, "chosen": string (the clearly better answer), '
                '"rejected": string (a plausible but worse answer: ' + (cfg.get("rejected_style") or
                "less helpful, subtly wrong, or ignores part of the request") + ")}")
    if mode == "augment":
        return '{"instruction": string, "response": string}'
    fields = cfg.get("fields") or ["input", "output"]
    return "{" + ", ".join(f'"{f}": string' for f in fields) + "}"


def _validate(mode: str, item, cfg: dict) -> dict | None:
    if not isinstance(item, dict):
        return None
    sysmsg = [{"role": "system", "content": cfg["system_prompt"]}] if cfg.get("system_prompt") else []
    s = lambda k: str(item.get(k) or "").strip()  # noqa: E731
    if mode in ("instructions", "knowledge_qa", "augment"):
        q, a = s("instruction") or s("question") or s("prompt"), s("response") or s("answer") or s("output")
        if len(q) < 3 or len(a) < 2:
            return None
        return {"messages": [*sysmsg, {"role": "user", "content": q}, {"role": "assistant", "content": a}]}
    if mode == "multiturn":
        msgs = ds.to_messages({"messages": item.get("messages") or []})
        return {"messages": [*sysmsg, *msgs]} if msgs and len(msgs) >= 2 else None
    if mode == "classification":
        labels = cfg.get("labels") or []
        label = s("label")
        match = next((lb for lb in labels if lb.lower() == label.lower()), None) if labels else label
        return {"text": s("text"), "label": match} if s("text") and match else None
    if mode == "preference":
        if not (s("prompt") and s("chosen") and s("rejected")) or s("chosen") == s("rejected"):
            return None
        return {"prompt": s("prompt"), "chosen": s("chosen"), "rejected": s("rejected")}
    fields = cfg.get("fields") or ["input", "output"]
    return {f: item.get(f) for f in fields} if all(item.get(f) not in (None, "") for f in fields) else None


def _topics(state, provider: str, cfg: dict, n: int) -> list[str]:
    topic = cfg.get("topic") or "general knowledge and everyday tasks"
    user = (f"List {n} distinct, specific sub-topics / scenarios for generating training examples about: {topic}. "
            "Cover easy to expert, different user types and formats. Return {\"items\": [string, ...]}.")
    try:
        items = parse_items(llm(state, provider, SYSTEM.replace("{language}", cfg.get("language", "English")), user,
                                temperature=1.0))
    except SynthError:
        items = []
    out = [str(x).strip() for x in items if str(x).strip()]
    return out or [topic]


def _batch_prompt(mode: str, cfg: dict, k: int, focus: str, context: dict | None, seeds: list) -> str:
    parts = [f"Generate {k} items. Schema of each item: {_schema(mode, cfg)}."]
    if cfg.get("topic") and mode != "knowledge_qa":
        parts.append(f"Overall domain: {cfg['topic']}.")
    if focus:
        parts.append(f"Focus for this batch: {focus}.")
    if mode == "knowledge_qa" and context:
        style = "include the necessary context inside the question" if cfg.get("self_contained", True) else \
            "the user will see the passage, so questions may refer to it"
        parts.append("Write questions a user could ask that are answered by the passage below, and answers that are "
                     f"correct, complete and use ONLY facts from the passage ({style}). Mix factual, how/why, "
                     "comparison and summary questions.\n\nPassage"
                     + (f" from \"{context.get('title')}\"" if context.get("title") else "") + ":\n\"\"\"\n"
                     + str(context.get("text", ""))[:6000] + "\n\"\"\"")
    if mode == "augment" and context:
        parts.append("Write NEW, different examples inspired by this one (change the scenario, details and wording; "
                     "keep the task type and quality bar). Original:\n" + json.dumps(context, ensure_ascii=False)[:4000])
    if mode == "classification":
        parts.append("Balance the labels across the batch." + (f" Label meanings: {cfg['label_notes']}" if cfg.get("label_notes") else ""))
    if cfg.get("style"):
        parts.append(f"Style / requirements: {cfg['style']}")
    if cfg.get("instructions"):
        parts.append(f"Instructions: {cfg['instructions']}")
    if seeds:
        parts.append("Examples of the desired quality (do NOT copy them):\n" + "\n".join(json.dumps(x, ensure_ascii=False)[:1500] for x in seeds[:3]))
    return "\n\n".join(parts)


def generate(state, cfg: dict, out: Path, job=None, log=lambda s: None) -> dict:
    """Run a generation job; rows are appended to `out` as they arrive so partial results are kept."""
    mode = cfg.get("mode", "instructions")
    if mode not in MODES:
        raise SynthError(f"unknown mode {mode}")
    cfg = {**DEFAULTS, **cfg}
    provider = helper.resolve(state, cfg.get("provider"))
    count, k = max(1, int(cfg["count"])), max(1, min(20, int(cfg["per_call"])))
    if mode == "classification" and not cfg.get("labels"):
        raise SynthError("add the labels for the classifier")
    if mode == "custom" and not cfg.get("instructions"):
        raise SynthError("describe what to generate")
    seeds = [x for x in (cfg.get("seed_examples") or []) if isinstance(x, dict)]
    contexts: list[dict] = []
    if mode in ("knowledge_qa", "augment"):
        src = cfg.get("source_dataset")
        if not src:
            raise SynthError("choose the source dataset")
        p = ds.path_for(ds.root_dir(state.settings), src)
        if not p.exists():
            raise SynthError(f"dataset {src} not found")
        contexts = ds.read_rows(p, 20000)
        if not contexts:
            raise SynthError(f"dataset {src} is empty")
        random.Random(cfg.get("seed", 0)).shuffle(contexts)
    calls = -(-count // k)
    focus = _topics(state, provider, cfg, min(60, max(5, calls))) if mode not in ("knowledge_qa", "augment") else []
    log(f"▶ generating {count} examples with {provider} · {k} per request · {len(focus) or len(contexts)} "
        f"{'topics' if focus else 'source rows'}")
    system = SYSTEM.replace("{language}", cfg.get("language") or "English")
    seen: set[str] = set()
    lock = threading.Lock()
    stats = {"written": 0, "invalid": 0, "duplicates": 0, "failed_calls": 0, "calls": 0}
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(i: int) -> None:
        if (job and job.cancelled) or stats["written"] >= count:
            return
        ctx = contexts[i % len(contexts)] if contexts else None
        f = focus[i % len(focus)] if focus else ""
        try:
            text = llm(state, provider, system, _batch_prompt(mode, cfg, k, f, ctx, seeds),
                       temperature=float(cfg["temperature"]), max_tokens=int(cfg["max_tokens"]))
        except SynthError as exc:
            with lock:
                stats["failed_calls"] += 1
            log(f"  ⚠ request failed: {exc}")
            return
        rows = []
        for item in parse_items(text):
            row = _validate(mode, item, cfg)
            if row is None:
                stats["invalid"] += 1
                continue
            if mode == "knowledge_qa" and ctx is not None:
                row["source"] = ctx.get("source") or ctx.get("title") or ""
                if cfg.get("keep_context"):
                    row["context"] = ctx.get("text", "")
            key = ds._norm_key(ds.row_text(row))[:400]
            with lock:
                if key in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(key)
            rows.append(row)
        with lock:
            room = count - stats["written"]
            rows = rows[:max(0, room)]
            ds.append_rows(out, rows)
            stats["written"] += len(rows)
            stats["calls"] += 1
            log(f"  +{len(rows)} · {stats['written']}/{count}")
            log("PROGRESS " + json.dumps({"done": stats["written"], "total": count}))

    max_calls = calls * 3 + 2
    with ThreadPoolExecutor(max_workers=max(1, min(8, int(cfg["workers"])))) as pool:
        i = 0
        while stats["written"] < count and i < max_calls and not (job and job.cancelled):
            batch = list(range(i, min(i + int(cfg["workers"]) * 2, max_calls)))
            list(pool.map(one, batch))
            i += len(batch)
            if stats["calls"] == 0 and stats["failed_calls"] >= 3:
                raise SynthError("the generator model keeps failing - check the provider (see messages above)")
    log(f"✔ {stats['written']} examples · {stats['invalid']} invalid and {stats['duplicates']} duplicate items dropped")
    return stats


# ------------------------------------------------------------------ AI quality scoring (curation step)
JUDGE = """You are a strict data-quality reviewer for LLM training data. Score each example 1-5:
5 = excellent (correct, helpful, well written), 4 = good, 3 = usable, 2 = poor (errors, vague, low effort), 1 = harmful/wrong/garbled.
{criteria}
Return ONLY {{"items": [{{"i": index, "score": 1-5, "reason": "few words"}}, ...]}} for every example."""


def ai_score(state, rows: list[dict], *, provider=None, min_score: int = 3, criteria: str = "", batch: int = 8,
             log=lambda s: None, cancelled=lambda: False) -> tuple[list[dict], list[tuple[dict, str]]]:
    prov = helper.resolve(state, provider)
    system = JUDGE.format(criteria=f"Extra criteria: {criteria}" if criteria else "")
    kept, dropped = [], []
    for start in range(0, len(rows), batch):
        if cancelled():
            kept += rows[start:]
            break
        chunk = rows[start:start + batch]
        user = "\n\n".join(f"Example {i}:\n{json.dumps(r, ensure_ascii=False)[:3000]}" for i, r in enumerate(chunk))
        try:
            scores = {int(x.get("i", -1)): x for x in parse_items(llm(state, prov, system, user, temperature=0.1,
                                                                        max_tokens=2048)) if isinstance(x, dict)}
        except SynthError as exc:
            log(f"  ⚠ scoring failed for rows {start}-{start + len(chunk)}: {exc} (kept)")
            kept += chunk
            continue
        for i, r in enumerate(chunk):
            s = scores.get(i)
            try:
                score = int(s.get("score")) if s else 5
            except (TypeError, ValueError):
                score = 5
            (kept.append(r) if score >= min_score else dropped.append((r, f"AI score {score}: {s.get('reason', '')}")))
        log(f"  scored {min(start + batch, len(rows))}/{len(rows)} · dropped {len(dropped)}")
        log("PROGRESS " + json.dumps({"done": min(start + batch, len(rows)), "total": len(rows)}))
    return kept, dropped


# ------------------------------------------------------------------ code generators
RUNNER = r'''#!/usr/bin/env python3
"""Runs a Modeler data generator: imports gen.py and calls generate(ctx). Rows go to MODELER_OUT as JSONL."""
import importlib.util, json, os, random, sys, time, urllib.request

PARAMS = json.loads(os.environ.get("MODELER_PARAMS") or "{}")


class Ctx:
    def __init__(self):
        self.n = int(os.environ.get("MODELER_N", "100"))
        self.seed = int(os.environ.get("MODELER_SEED", "0"))
        self.rng = random.Random(self.seed)
        self.params = PARAMS
        self.out_path = os.environ.get("MODELER_OUT", "dataset.jsonl")
        os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
        self._f = open(self.out_path, "a", encoding="utf-8")
        self.count, self._last = 0, 0.0

    def emit(self, row):
        """Write one example (a dict)."""
        if not isinstance(row, dict):
            raise TypeError("emit() takes a dict")
        self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.count += 1
        if time.time() - self._last > 1 or self.count == self.n:
            self._f.flush()
            self._last = time.time()
            print("PROGRESS " + json.dumps({"done": self.count, "total": self.n}), flush=True)

    def done(self):
        return self.count >= self.n

    def log(self, *a):
        print(*a, flush=True)

    def llm(self, prompt, system=None, temperature=0.8, max_tokens=1024, model=None):
        """Chat completion from the endpoint chosen in Modeler (OpenAI-compatible). Returns the text."""
        url = os.environ.get("MODELER_LLM_URL")
        if not url:
            raise RuntimeError("no LLM endpoint chosen for this generator - pick one in Modeler")
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = json.dumps({"model": model or os.environ.get("MODELER_LLM_MODEL") or "default", "messages": msgs,
                           "temperature": temperature, "max_tokens": max_tokens}).encode()
        headers = {"Content-Type": "application/json"}
        if os.environ.get("MODELER_LLM_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["MODELER_LLM_KEY"]
        for attempt in range(5):
            try:
                req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=300) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"] or ""
            except Exception as exc:  # retry rate limits / transient errors
                if attempt == 4:
                    raise
                print(f"  llm retry ({exc})", flush=True)
                time.sleep(2 * (attempt + 1))

    def llm_json(self, prompt, system=None, **kw):
        """Like llm() but parses JSON from the answer (object or list)."""
        import re
        text = self.llm(prompt, system=(system or "") + "\nAnswer with JSON only.", **kw)
        m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        return json.loads(m.group(1) if m else text)


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = Ctx()
    print(f"▶ generating {ctx.n} rows → {ctx.out_path}", flush=True)
    mod.generate(ctx)
    ctx._f.close()
    print("PROGRESS " + json.dumps({"done": ctx.count, "total": ctx.n}), flush=True)
    print(f"✔ wrote {ctx.count} rows", flush=True)
'''

CODE_TEMPLATES = {
    "math": {"title": "Math word problems (pure Python, exact answers)", "packages": "", "code": '''\
def generate(ctx):
    """Arithmetic word problems with step-by-step solutions. Answers are computed, so they are always right."""
    names = ["Ava", "Liam", "Noah", "Mia", "Zara", "Ken", "Priya", "Omar"]
    items = ["apples", "books", "stickers", "marbles", "coins", "cards"]
    while not ctx.done():
        who, thing = ctx.rng.choice(names), ctx.rng.choice(items)
        a, b, c = ctx.rng.randint(3, 60), ctx.rng.randint(2, 40), ctx.rng.randint(2, 9)
        q = f"{who} has {a} {thing}, buys {b} more, then shares them equally among {c} friends. How many does each friend get, and how many are left over?"
        total = a + b
        each, left = divmod(total, c)
        answer = (f"{who} starts with {a} and buys {b}, so {a} + {b} = {total} {thing}.\\n"
                  f"Sharing among {c}: {total} ÷ {c} = {each} remainder {left}.\\n"
                  f"Each friend gets **{each}** {thing} and **{left}** are left over.")
        ctx.emit({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]})
'''},
    "faker": {"title": "Support tickets with Faker + labels (classification)", "packages": "faker", "code": '''\
from faker import Faker


def generate(ctx):
    """Realistic support tickets for a ticket-routing classifier."""
    fake = Faker()
    Faker.seed(ctx.seed)
    issues = {
        "billing": ["I was charged twice for order {o}", "Refund for invoice {o} hasn't arrived", "Why did my plan price change?"],
        "technical": ["The app crashes when I open {p}", "I can't log in since the update", "Sync stopped working on my {p}"],
        "shipping": ["Order {o} is late", "Package marked delivered but not here", "Can I change the address for {o}?"],
    }
    while not ctx.done():
        label = ctx.rng.choice(list(issues))
        line = ctx.rng.choice(issues[label]).format(o=fake.bothify("#####-??").upper(), p=fake.word())
        text = f"Hi, {line}. {fake.sentence(nb_words=12)} Thanks, {fake.first_name()}"
        ctx.emit({"text": text, "label": label})
'''},
    "llm_sql": {"title": "Text-to-SQL from your schema (Python + LLM)", "packages": "", "code": '''\
SCHEMA = """
customers(id, name, country, created_at)
orders(id, customer_id, total, status, created_at)
items(id, order_id, sku, qty, price)
"""


def generate(ctx):
    """Asks the chosen LLM for questions about the schema, then for the SQL. Needs an LLM endpoint."""
    while not ctx.done():
        batch = ctx.llm_json(
            f"Schema:\\n{SCHEMA}\\nWrite 5 varied, realistic business questions about this data and the correct "
            "SQLite query for each. JSON list of {\\"question\\": ..., \\"sql\\": ...}.", temperature=1.0)
        for x in batch:
            if ctx.done():
                break
            ctx.emit({"messages": [
                {"role": "system", "content": "Translate questions to SQLite. Schema:" + SCHEMA},
                {"role": "user", "content": x["question"]},
                {"role": "assistant", "content": x["sql"]}]})
'''},
    "function_calling": {"title": "Function-calling / JSON tool use (Python + LLM)", "packages": "", "code": '''\
import json

TOOLS = [
    {"name": "get_weather", "parameters": {"city": "string", "unit": "celsius|fahrenheit"}},
    {"name": "create_event", "parameters": {"title": "string", "date": "YYYY-MM-DD", "time": "HH:MM"}},
    {"name": "search_flights", "parameters": {"from": "IATA", "to": "IATA", "date": "YYYY-MM-DD"}},
]


def generate(ctx):
    """User requests -> the exact tool call as JSON. The LLM writes requests; the call is validated here."""
    while not ctx.done():
        tool = ctx.rng.choice(TOOLS)
        x = ctx.llm_json(f"Invent a natural user request that needs this tool: {json.dumps(tool)}. "
                         "Return {\\"request\\": ..., \\"arguments\\": {...}} with every parameter filled.")
        if set(x.get("arguments", {})) != set(tool["parameters"]):
            continue  # reject calls with missing/extra arguments
        call = json.dumps({"name": tool["name"], "arguments": x["arguments"]})
        ctx.emit({"messages": [
            {"role": "system", "content": "You can call tools: " + json.dumps(TOOLS)},
            {"role": "user", "content": x["request"]},
            {"role": "assistant", "content": call}]})
'''},
    "vllm": {"title": "Bulk generation with vLLM on a GPU (RunPod)", "packages": "vllm", "code": '''\
def generate(ctx):
    """Fast offline generation with vLLM on an NVIDIA GPU. Set params: {"model": "Qwen/Qwen2.5-7B-Instruct", "topic": "..."}"""
    from vllm import LLM, SamplingParams

    model = ctx.params.get("model", "Qwen/Qwen2.5-7B-Instruct")
    topic = ctx.params.get("topic", "practical Python programming")
    llm = LLM(model=model, max_model_len=4096)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1024, seed=ctx.seed)

    def chat(prompts):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        return [o.outputs[0].text.strip() for o in llm.generate(texts, sp)]

    while not ctx.done():
        n = min(256, ctx.n - ctx.count)
        questions = chat([f"Write one specific, realistic question a user might ask about {topic}. "
                          f"Variation #{ctx.rng.randint(0, 10**9)}. Output only the question." for _ in range(n)])
        answers = chat(questions)
        for q, a in zip(questions, answers):
            if q and a:
                ctx.emit({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
'''},
    "blank": {"title": "Blank generator", "packages": "", "code": '''\
def generate(ctx):
    """Write your generator. Call ctx.emit({...}) for each example until ctx.done().
    Available: ctx.n, ctx.rng (seeded random), ctx.params (dict), ctx.llm(prompt), ctx.llm_json(prompt), ctx.log(...)"""
    while not ctx.done():
        ctx.emit({"text": f"example {ctx.count}"})
'''},
}

CODE_SYSTEM = """You write Python data generators for Modeler. Contract:
- Define `def generate(ctx):` and call `ctx.emit(dict)` once per example until `ctx.done()` is True.
- ctx.n (target rows), ctx.rng (seeded random.Random), ctx.params (dict from the user), ctx.log(*args),
  ctx.llm(prompt, system=None, temperature=0.8, max_tokens=1024) -> str and ctx.llm_json(prompt, ...) -> parsed JSON
  call the LLM endpoint the user picked (only use them if the task needs a model).
- Prefer rows in chat format {"messages": [{"role": "user"|"assistant"|"system", "content": str}, ...]}, or
  {"text": str, "label": str} for classifiers, or {"prompt", "chosen", "rejected"} for preference data.
- Compute answers in code whenever possible so they are always correct; validate LLM output and skip bad rows.
- Imports at the top; list third-party packages in a first-line comment `# packages: faker numpy` (none if not needed).
Return ONLY the Python code, no explanation, no markdown fences."""


def write_code(state, description: str, current: str = "", provider=None) -> dict:
    prov = helper.resolve(state, provider)
    user = f"Write a generator for: {description}"
    if current.strip():
        user += f"\n\nImprove / change this existing generator accordingly:\n```python\n{current[:12000]}\n```"
    text = llm(state, prov, CODE_SYSTEM, user, temperature=0.3, max_tokens=4096, json_mode=False)
    code = re.sub(r"^```(?:python)?\s*\n|\n?```\s*$", "", text.strip())
    m = re.match(r"#\s*packages:\s*(.*)", code)
    pkgs = (m.group(1).strip() if m else "")
    pkgs = "" if pkgs.lower() in ("none", "-") else pkgs
    return {"code": code, "packages": pkgs, "provider": prov}


def check_code(code: str) -> None:
    try:
        compile(code, "gen.py", "exec")
    except SyntaxError as exc:
        raise SynthError(f"gen.py line {exc.lineno}: {exc.msg}")
    if not re.search(r"^def generate\s*\(", code, re.M):
        raise SynthError("the generator must define `def generate(ctx):`")


def code_files(code: str) -> dict[str, str]:
    check_code(code)
    return {"gen.py": code, "modeler_gen_runner.py": RUNNER}


def packages(spec: str) -> list[str]:
    pk = [p for p in re.split(r"[\s,]+", spec or "") if p]
    bad = [p for p in pk if not re.fullmatch(r"[A-Za-z0-9][\w.\-\[\]=<>~!]*", p)]
    if bad:
        raise SynthError(f"bad package name: {bad[0]}")
    return pk


def local_command(work: Path, pkgs: list[str]) -> list[str]:
    withs = [x for p in pkgs for x in ("--with", p)]
    return [*UV_PY, *withs, "python", str(work / "modeler_gen_runner.py")]


def cloud_spec(code: str, pkgs: list[str], name: str, n: int, seed: int, params: dict, llm_env: dict) -> dict:
    from .cloudrun import WORK
    files = {f"gen/{k}": v for k, v in code_files(code).items()}
    env_lines = "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in {
        "MODELER_N": n, "MODELER_SEED": seed, "MODELER_PARAMS": json.dumps(params),
        "MODELER_OUT": f"{WORK}/out/{name}/{name}.jsonl", **llm_env}.items())
    withs = " ".join(f"--with {shlex.quote(p)}" for p in pkgs)
    files["run.sh"] = (f"set -euo pipefail\n{env_lines}\nmkdir -p {WORK}/out/{name}\n"
                       f"uv run --no-project --python 3.12 {withs} python {WORK}/gen/modeler_gen_runner.py\n")
    return {"files": files, "result": f"{WORK}/out/{name}", "title": f"Generate data → {name} (RunPod)", "name": f"gen-{name}"}
