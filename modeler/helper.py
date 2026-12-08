"""Modeler AI helper: the in-app chatbot and "Fix with AI" diagnoses.

The model sees a snapshot of the app (machine, endpoints, downloads, recent jobs) and, for a diagnosis,
the logs and settings of one failing thing. Secrets are never included (and token-like strings in logs are
redacted). A diagnosis may propose *actions*; only a small whitelist is accepted, and every value is checked
here before the UI may offer it as a one-click fix.
"""

from __future__ import annotations

import json
import re
import time
from typing import Iterator

import httpx

from . import capacity, gemini, runpod
from .deploy import BACKENDS, Endpoint

PAGES = ("home", "discover", "downloads", "library", "analyze", "assistant", "quantize", "designer", "deploy",
         "playground", "data", "train", "settings")
QUANT = (None, "awq", "gptq", "fp8", "bitsandbytes", "awq_marlin", "gptq_marlin", "compressed-tensors")
LOG_TAIL = 150

APP_GUIDE = """\
Modeler is a desktop app (macOS/Linux) for working with open-weight LLMs. Pages (link to them as [Name](#/page)):
- Home (#/home): overview, quick actions.
- Discover (#/discover): search Hugging Face, pick exact files (e.g. one GGUF quant) and download.
- Downloads (#/downloads): resumable downloads; pause/resume; survive offline and restarts; parallel connections.
- Library (#/library): models on disk, disk usage, quality badges, move to Trash, "use" menu (deploy, quantize, analyze).
- Analyze & Plan (#/analyze): Gemini reads a model's code/config and says what to change to run it on this machine;
  capacity planner sizes memory and recommends RunPod GPUs (users, tokens/s, context, budget), incl. replicas.
- Code Assistant (#/assistant): runs Claude Code, Codex or Gemini CLI in a model folder to edit code.
- Quantize (#/quantize): MLX (Apple), GGUF via llama.cpp (any machine), and NVIDIA-only GPTQ/AWQ/FP8/bitsandbytes,
  which can run on a RunPod GPU pod ("Run on RunPod") and download back. Quality check compares perplexity.
- Data Studio (#/data): training datasets (JSONL in <downloads>/datasets). Import files/paste/Hugging Face, view, edit
  rows, merge, split, sample, convert formats (chat, instruction, Q&A, preference, labelled text, raw text). Knowledge
  curation: turn PDFs, Word, HTML, code, notebooks and URLs into cleaned text chunks; curation steps (strip HTML, normalise,
  length/quality filters, language, PII redaction, exact + near-duplicate removal, AI quality scoring). AI generation:
  synthetic instructions, Q&A from documents, multi-turn chats, classification, preference pairs, augmentation (Gemini or
  any endpoint). Code generators: Python `generate(ctx)` scripts (templates or AI-written) run here or on RunPod.
- Train (#/train): fine-tune LLMs - SFT, DPO (preferences) or continued pre-training; LoRA, QLoRA (NVIDIA) or full;
  PyTorch (CUDA/Apple GPU/CPU) or MLX on Apple Silicon; here or on a RunPod GPU, with live loss charts. Neural-network
  heads: custom layers (linear, activation, dropout, norms, residual MLP) on any transformer backbone for classification,
  multi-label or regression; frozen, LoRA or full backbone; deploy with the Task server (/v1/classify).
  Training problems: out of memory → smaller batch/max length, gradient checkpointing, LoRA/QLoRA, or RunPod;
  QLoRA needs NVIDIA; MLX does not do DPO; RunPod runs need the base model as a Hugging Face repo id.
- Distill Designer (#/designer): drag-and-drop teacher→student pipelines (logit KD, synthetic data, LoRA) compiled to
  PyTorch; run locally or on RunPod.
- Deploy (#/deploy): local OpenAI-compatible servers (MLX server, llama.cpp server, vLLM on NVIDIA, Ollama) or vLLM pods
  on RunPod (GPU, count, max context, quantization, replicas, idle auto-stop, autoscale, speed test). Cost bar shows
  monthly spend and budget.
- Playground (#/playground): chat with any endpoint, A/B compare two.
- Settings (#/settings): HF token, Gemini key, RunPod key, folders (downloads, llama.cpp), budget, updates, theme.

Common deployment problems and fixes:
- vLLM "max seq len ... larger than the maximum number of tokens that can be stored in KV cache" or CUDA out of memory:
  lower max_model_len, use a quantized repo (AWQ/GPTQ), more GPUs (tensor parallel), or a bigger GPU.
- vLLM "Bfloat16 is only supported on GPUs with compute capability >= 8.0": choose an Ampere+ GPU (A40, A100, L40S, 4090...).
- Gated repos (Llama, Gemma, Mistral): 401/403 from Hugging Face; accept the licence on huggingface.co and set the HF token.
- RunPod pod stuck "starting": image pull + model download can take 5-20 min for big models; the proxy returns 502/404
  until vLLM listens on port 8000. No GPUs available in the region = choose community cloud or another GPU.
- Local MLX server needs mlx-lm (fetched with uv automatically) and an MLX-format or safetensors model on Apple Silicon.
- llama.cpp server needs llama-server on PATH (brew install llama.cpp) and a .gguf file.
- Ollama needs the Ollama app running.
- Port already in use: relaunch (a free port is picked automatically).
- Not every model is a chat model. mlx-lm / llama.cpp chat / vLLM chat only run text-generation LLMs. Embedding models
  (BERT, MiniLM, BGE, E5, nomic-embed, sentence-transformers), rerankers, classifiers, T5/BART, Whisper and many
  vision-language models run with Modeler's **Task server** engine (Deploy → Engine → Task server, picked automatically):
  /v1/embeddings, /v1/rerank, /v1/classify, /v1/audio/transcriptions, or /v1/chat/completions for T5/BART/vision.
  "Model type bert not supported" from mlx-lm means an embedding model was launched on the chat engine.
  Image-generation (diffusion) models are not served by Modeler.
- Every model card in Discover and Library shows "Will it work here?" with the right engine, and AI tips.
- Downloads: disk full → free space or change the download folder; 401/403 → HF token; network errors resume by themselves.
"""

TIPS_SYSTEM = """\
You are Modeler's model advisor. Given facts about one model and the user's machine, write short, practical tips in
Markdown with exactly these sections:
### Will it work here?
One line verdict starting with ✅, ⚠️ or ❌, then 1-2 sentences why (task type, engine support, memory).
### Best way to run it in Modeler
Numbered steps using Modeler's pages and engines (MLX server, llama.cpp server, vLLM, Ollama, Task server, RunPod).
### How to use it
What it is good for, then ONE short example request for its API route as a fenced code block on its own lines
(curl or Python with the openai package, base URL http://127.0.0.1:PORT/v1).
### Watch out for
2-3 bullets (licence/gating, memory, context length, quality, quirks from the model card).
Use only the facts given and well-known facts about the model family. Under 260 words. Never invent benchmark numbers.
Write code ONLY in fenced blocks that start and end on their own lines.

{guide}
"""

ADVICE_SYSTEM = """\
You are a senior LLM engineer reviewing a user's Playground session in Modeler (a desktop app that serves models
locally or on RunPod). You get the conversation(s), the sampling settings, live speed numbers, the endpoint and model
facts and the machine. Give expert, specific advice based on what actually happened in THIS conversation - quote
short bits of it when useful. Markdown, these sections:
### Verdict
One or two lines: how well the model is doing for what the user is trying to do (start with ✅, ⚠️ or ❌).
### What the answers show
2-4 bullets: correctness, hallucinations, instruction following, format, verbosity, repetition, refusals, truncation
(answer cut at max tokens), signs of a wrong chat template (echoing role tags, rambling, never stopping) or of a
base (non-instruct) model. In A/B mode compare A and B directly and say which is better and why.
### Do this next
Numbered, concrete changes: prompt wording, system prompt, temperature / max tokens values, context length, a
different model size or quantization, an instruct variant, or an engine change - using Modeler's pages as links like
[Deploy](#/deploy), [Quantize](#/quantize), [Analyze & Plan](#/analyze). Mention speed only if it matters
(compare tok/s with what this machine/GPU should give).
### Better system prompt
Only if it would help: a ready-to-use system prompt for what the user is doing, in a fenced block with the language
tag `system` (```system on its own line).
### Suggested settings
Only if a change would help: one fenced block with the language tag `settings` holding JSON like
{{"temperature": 0.3, "max_tokens": 1024}}.
Under 350 words outside the code blocks. Never invent benchmark numbers. Code ONLY in fenced blocks that start and end
on their own lines.

{guide}
"""

CHAT_SYSTEM = """\
You are the built-in assistant of Modeler. Help the user use the app and fix problems with downloading, planning,
quantizing, distilling and deploying models. Be concrete and brief: short paragraphs or bullet lists, exact settings,
values and shell commands (code ONLY in fenced blocks that start and end on their own lines). Refer to app pages
as Markdown links like [Deploy](#/deploy). Use the live app snapshot
below; if information is missing, say what to check. Never ask for or repeat API keys.

{guide}
"""

DIAG_SYSTEM = """\
You are Modeler's troubleshooting engine. Diagnose why the item below failed (or is stuck) and propose fixes.
Answer with ONE JSON object and nothing else:
{{
  "summary": "one sentence a non-expert understands",
  "cause": "the most likely root cause, citing the log line or setting that shows it",
  "confidence": "high" | "medium" | "low",
  "fixes": [
    {{"title": "short imperative title", "detail": "Markdown: why this helps and exactly what to do",
      "action": null | <one action object>}}
  ]
}}
Order fixes from most to least likely to work; 1-4 fixes. Allowed action objects (use only these, only when they apply
to this item, else null):
{actions}
{guide}
"""

ACTIONS_DOC = {
    "endpoint_local": '{"type": "relaunch", "changes": {"backend": "mlx|llamacpp|vllm|ollama", "ctx": <int context length>}} '
                      '- restart this local server with these changes (only include keys that change)',
    "endpoint_runpod": '{"type": "relaunch", "changes": {"gpu_id": "<RunPod gpuTypeId from the list>", "gpu_count": <1-8>, '
                       '"max_model_len": <int>, "quantization": null|"awq"|"gptq"|"fp8"|"bitsandbytes", "model": "<org/repo>"}} '
                       '- terminate the pods and launch new ones with these changes (only include keys that change)',
    "download": '{"type": "resume_download"} - retry/resume this download',
    "any": '{"type": "open", "page": "<one of: ' + ", ".join(PAGES) + '>"} - open an app page (e.g. settings to add a token)',
}

SECRET_RE = re.compile(r"(hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,}|rpa_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|"
                       r"(?i:(?:api[_-]?key|token|password|authorization)[\"']?\s*[:=]\s*[\"']?(?:Bearer\s+)?)[A-Za-z0-9._~+/-]{12,})")


class HelperError(RuntimeError):
    pass


def _tips_path():
    from .config import app_dir
    return app_dir() / "model_tips.json"


def load_tips() -> dict:
    try:
        return json.loads(_tips_path().read_text())
    except (OSError, ValueError):
        return {}


def save_tips(cache: dict) -> None:
    items = sorted(cache.items(), key=lambda kv: kv[1].get("t", 0))[-300:]  # keep the newest 300
    _tips_path().write_text(json.dumps(dict(items)))


def model_tips(state, info: dict, readme: str = "", provider: str | None = None) -> dict:
    """AI-written "will it work / how to run / how to use" tips for one model on this machine."""
    facts = {"model": {k: v for k, v in info.items() if k not in ("tips",)}, "rule_based_tips": info.get("tips"),
             "machine": state.system_summary()}
    user = ("Facts:\n```json\n" + redact(json.dumps(facts, indent=1, default=str))[:20_000] + "\n```\n\n"
            + (f"Model card excerpt:\n```\n{redact(readme)[:6000]}\n```" if readme else "(no model card)"))
    prov = resolve(state, provider)
    text = complete(state, prov, TIPS_SYSTEM.format(guide=APP_GUIDE), [{"role": "user", "content": user}])
    return {"markdown": text.strip(), "provider": prov, "t": time.time()}


def redact(text: str) -> str:
    return SECRET_RE.sub(lambda m: m.group(0)[:6] + "…[redacted]", text)


# ------------------------------------------------------------------ context
def _ep_dict(ep: Endpoint, now: float) -> dict:
    d = {k: v for k, v in ep.public().items() if k not in ("api_key",)}
    d["launch"] = {k: v for k, v in (ep.launch or {}).items() if k not in ("token",)}
    d["age_min"] = round((now - ep.created) / 60, 1)
    return d


def snapshot(state, page: str = "") -> dict:
    """Compact live picture of the app for the chatbot."""
    now = time.time()
    jobs = state.jobs.list()[:8]
    return {
        "app_version": state.system().get("version"),
        "current_page": page or "unknown",
        "machine": state.system_summary(),
        "keys_set": {k: bool(state.settings.get(k)) for k in ("hf_token", "gemini_api_key", "runpod_api_key")},
        "endpoints": [{k: e.get(k) for k in ("name", "kind", "status", "backend", "model", "detail", "price_hr")}
                      for e in state.endpoints.list()],
        "downloads": [{"name": d["name"], "status": d["status"], "error": d.get("error"),
                       "progress": f"{d['downloaded'] / d['total'] * 100:.0f}%" if d.get("total") else None}
                      for d in state.downloads.list()[:10]],
        "recent_jobs": [{"title": j["title"], "kind": j["kind"], "status": j["status"], "last_line": j["last_line"][-200:],
                         "minutes_ago": round((now - j["started"]) / 60)} for j in jobs],
        "monthly_budget": state.settings.get("monthly_budget"),
    }


def _job_context(state, job_id: str) -> dict:
    job = state.jobs.get(job_id)
    logs = state.jobs.logs(job_id, max(0, job.base + len(job.lines) - LOG_TAIL))
    return {"title": job.title, "kind": job.kind, "status": job.status, "returncode": job.returncode,
            "command": " ".join(job.cmd)[:600], "cwd": job.cwd,
            "meta": {k: v for k, v in job.meta.items() if not callable(v) and k not in ("token",)},
            "runtime_s": round((job.ended or time.time()) - job.started), "log_tail": logs["lines"]}


def _probe(ep: Endpoint) -> str:
    if not ep.base_url:
        return "no URL"
    try:
        headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
        r = httpx.get(ep.base_url.rstrip("/") + "/models", headers=headers, timeout=8)
        return f"GET /models → HTTP {r.status_code}: {r.text[:300]}"
    except httpx.HTTPError as exc:
        return f"GET /models → {type(exc).__name__}: {exc}"


def gather(state, kind: str, item_id: str) -> tuple[dict, str]:
    """(context, action profile) for one endpoint, job or download."""
    now = time.time()
    if kind == "endpoint":
        try:
            ep = state.endpoints.get(item_id)
        except KeyError:
            raise HelperError("that endpoint no longer exists")
        ctx: dict = {"endpoint": _ep_dict(ep, now)}
        members = state.endpoints.members_of(ep)
        if ep.kind == "group":
            ctx["replicas"] = [_ep_dict(m, now) for m in members]
        if ep.kind == "local" and ep.job_id:
            try:
                ctx["server_log"] = _job_context(state, ep.job_id)
            except KeyError:
                pass
        if ep.kind in ("runpod", "group"):
            key = state.settings.get("runpod_api_key")
            pods = []
            for m in members[:4]:
                info: dict = {"name": m.name, "status": m.status, "probe": _probe(m)}
                if key and m.pod_id:
                    try:
                        pod = runpod.get_pod(key, m.pod_id)
                        info["runpod"] = {k: pod.get(k) for k in ("desiredStatus", "lastStatusChange", "costPerHr", "gpu",
                                                                   "machine", "runtime", "imageName", "lastStartedAt")
                                          if pod.get(k) is not None}
                    except Exception as exc:  # noqa: BLE001 - context only
                        info["runpod"] = f"could not read pod: {exc}"
                pods.append(info)
            ctx["pods"] = pods
            ctx["note"] = "RunPod does not expose container logs through its API; use the pod status and probe."
            ctx["gpu_catalogue"] = [{"gpu_id": g.id, "vram_gb": g.vram_gb, "price_hr": g.price_hr, "fp8": g.fp8}
                                    for g in capacity.load_gpus()]
            profile = "endpoint_runpod"
        elif ep.kind == "local":
            ctx["local_backends"] = {k: v["label"] for k, v in BACKENDS.items()}
            profile = "endpoint_local"
        else:
            ctx["probe"] = _probe(ep)
            profile = "any"
        return ctx, profile
    if kind == "job":
        try:
            ctx = {"job": _job_context(state, item_id)}
        except KeyError:
            raise HelperError("that job is no longer in memory (jobs are kept until the app restarts)")
        ep_id = ctx["job"]["meta"].get("endpoint")
        if ep_id and ep_id in state.endpoints.endpoints:
            ctx["endpoint"] = _ep_dict(state.endpoints.endpoints[ep_id], now)
        return ctx, "any"
    if kind == "download":
        try:
            d = state.downloads.get(item_id).to_dict()
        except KeyError:
            raise HelperError("that download no longer exists")
        files = [{k: f.get(k) for k in ("rel_path", "size", "downloaded", "status", "error")} for f in d["files"]]
        ctx = {"download": {k: d.get(k) for k in ("name", "source", "repo", "dest_dir", "status", "error", "use_hf_auth")},
               "files": [f for f in files if f["status"] != "done"][:20] or files[:5]}
        try:
            from .downloader import fmt_bytes, free_bytes
            from pathlib import Path
            ctx["free_disk"] = fmt_bytes(free_bytes(Path(d["dest_dir"])))
        except Exception:  # noqa: BLE001
            pass
        return ctx, "download"
    raise HelperError(f"unknown item kind {kind!r}")


# ------------------------------------------------------------------ actions
def validate_action(action, profile: str) -> dict | None:
    """Return a cleaned action allowed for this item, or None."""
    if not isinstance(action, dict):
        return None
    t = action.get("type")
    if t == "open":
        return {"type": "open", "page": action["page"]} if action.get("page") in PAGES else None
    if t == "resume_download" and profile == "download":
        return {"type": "resume_download"}
    if t != "relaunch" or profile not in ("endpoint_local", "endpoint_runpod"):
        return None
    ch, out = action.get("changes") or {}, {}
    if not isinstance(ch, dict):
        return None
    if profile == "endpoint_local":
        if ch.get("backend") in BACKENDS:
            out["backend"] = ch["backend"]
        if isinstance(ch.get("ctx"), (int, float)) and 256 <= int(ch["ctx"]) <= 1_048_576:
            out["ctx"] = int(ch["ctx"])
    else:
        ids = {g.id for g in capacity.load_gpus()}
        if ch.get("gpu_id") in ids:
            out["gpu_id"] = ch["gpu_id"]
        if isinstance(ch.get("gpu_count"), (int, float)) and 1 <= int(ch["gpu_count"]) <= 8:
            out["gpu_count"] = int(ch["gpu_count"])
        if isinstance(ch.get("max_model_len"), (int, float)) and 256 <= int(ch["max_model_len"]) <= 1_048_576:
            out["max_model_len"] = int(ch["max_model_len"])
        if "quantization" in ch and ch["quantization"] in QUANT:
            out["quantization"] = ch["quantization"]
        if isinstance(ch.get("model"), str) and re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", ch["model"]):
            out["model"] = ch["model"]
    return {"type": "relaunch", "changes": out} if out else None


def parse_diagnosis(text: str, profile: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0) if m else text)
    except (ValueError, AttributeError):
        return {"summary": "The AI answered in free text.", "cause": "", "confidence": "low",
                "fixes": [{"title": "Suggested steps", "detail": text.strip()[:6000], "action": None}]}
    fixes = []
    for f in (data.get("fixes") or [])[:4]:
        if isinstance(f, dict) and f.get("title"):
            fixes.append({"title": str(f["title"])[:160], "detail": str(f.get("detail") or "")[:4000],
                          "action": validate_action(f.get("action"), profile)})
    conf = data.get("confidence") if data.get("confidence") in ("high", "medium", "low") else "medium"
    return {"summary": str(data.get("summary") or "")[:500], "cause": str(data.get("cause") or "")[:2000],
            "confidence": conf, "fixes": fixes}


# ------------------------------------------------------------------ providers
def providers(state) -> list[dict]:
    out = [{"id": "gemini", "label": f"Gemini ({state.settings.get('gemini_model')})",
            "ready": bool(state.settings.get("gemini_api_key"))}]
    for e in state.endpoints.list():
        if e["status"] == "ready":
            out.append({"id": f"endpoint:{e['id']}", "label": f"{e['name']} (your endpoint)", "ready": True})
    return out


def resolve(state, provider: str | None) -> str:
    provider = provider or state.settings.get("helper_provider") or "auto"
    ready = [p["id"] for p in providers(state) if p["ready"]]
    if provider != "auto" and provider in ready:
        return provider
    if provider != "auto" and provider.startswith("endpoint:"):
        raise HelperError("The chosen endpoint is not running - pick another AI in the helper's menu.")
    if ready:
        return ready[0]
    raise HelperError("The AI helper needs a Gemini API key (Settings → Keys) or a running model endpoint (Deploy).")


def _endpoint(state, provider: str) -> Endpoint:
    try:
        return state.endpoints.route(provider.split(":", 1)[1])
    except (KeyError, RuntimeError) as exc:
        raise HelperError(f"endpoint unavailable: {exc}")


def complete(state, provider: str, system: str, messages: list[dict], json_mode: bool = False) -> str:
    if provider == "gemini":
        try:
            return gemini.chat(state.settings.get("gemini_api_key"), messages, state.settings.get("gemini_model"),
                               system=system, json_mode=json_mode)
        except gemini.GeminiError as exc:
            raise HelperError(str(exc))
    ep = _endpoint(state, provider)
    headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
    body = {"model": ep.model or "default", "messages": [{"role": "system", "content": system}, *messages],
            "temperature": 0.2, "max_tokens": 1800}
    try:
        r = httpx.post(f"{ep.base_url}/chat/completions", json=body, headers=headers, timeout=180)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        raise HelperError(f"{ep.name} did not answer: {exc}")


def stream(state, provider: str, system: str, messages: list[dict]) -> Iterator[str]:
    if provider == "gemini":
        try:
            yield from gemini.stream_chat(state.settings.get("gemini_api_key"), messages,
                                          state.settings.get("gemini_model"), system=system)
        except gemini.GeminiError as exc:
            raise HelperError(str(exc))
        return
    ep = _endpoint(state, provider)
    headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
    body = {"model": ep.model or "default", "messages": [{"role": "system", "content": system}, *messages],
            "temperature": 0.4, "max_tokens": 1500, "stream": True}
    try:
        with httpx.stream("POST", f"{ep.base_url}/chat/completions", json=body, headers=headers,
                          timeout=httpx.Timeout(10, read=300)) as r:
            if r.status_code != 200:
                r.read()
                raise HelperError(f"{ep.name}: HTTP {r.status_code} {r.text[:200]}")
            for line in r.iter_lines():
                data = line[5:].strip() if line.startswith("data:") else ""
                if not data or data == "[DONE]":
                    continue
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                except (ValueError, KeyError, IndexError):
                    continue
                if delta:
                    yield delta
    except httpx.HTTPError as exc:
        raise HelperError(f"{ep.name} did not answer: {exc}")


# ------------------------------------------------------------------ entry points
def diagnose(state, kind: str, item_id: str, provider: str | None = None, note: str = "") -> dict:
    ctx, profile = gather(state, kind, item_id)
    actions = "\n".join(f"- {ACTIONS_DOC[k]}" for k in dict.fromkeys((profile, "any")))
    system = DIAG_SYSTEM.format(actions=actions, guide=APP_GUIDE)
    payload = {"item_kind": kind, "item": ctx, "machine": state.system_summary(),
               "keys_set": {k: bool(state.settings.get(k)) for k in ("hf_token", "gemini_api_key", "runpod_api_key")}}
    user = "Diagnose this:\n```json\n" + redact(json.dumps(payload, indent=1, default=str))[:60_000] + "\n```"
    if note:
        user += f"\n\nThe user adds: {note[:1000]}"
    prov = resolve(state, provider)
    text = complete(state, prov, system, [{"role": "user", "content": user}], json_mode=True)
    return {**parse_diagnosis(text, profile), "provider": prov, "item": {"kind": kind, "id": item_id},
            "context": redact(json.dumps(ctx, default=str))[:20_000]}


def chat_system(state, page: str = "", focus: dict | None = None) -> str:
    system = CHAT_SYSTEM.format(guide=APP_GUIDE)
    system += "\n\nLive app snapshot:\n```json\n" + redact(json.dumps(snapshot(state, page), default=str))[:20_000] + "\n```"
    if focus and focus.get("kind") and focus.get("id"):
        try:
            ctx, _ = gather(state, focus["kind"], focus["id"])
            system += (f"\n\nThe user is asking about this {focus['kind']} (details and logs):\n```json\n"
                       + redact(json.dumps(ctx, default=str))[:40_000] + "\n```")
        except HelperError:
            pass
    return system


def advice_context(state, body: dict) -> list[dict]:
    """The user turn for ADVICE_SYSTEM: what happened in the Playground plus endpoint/model/machine facts."""
    from . import modelinfo
    sides = []
    for side in body.get("sides") or []:
        ep = state.endpoints.endpoints.get(str(side.get("endpoint_id") or ""))
        info = {}
        if ep is not None:
            info = {k: v for k, v in _ep_dict(ep, time.time()).items()
                    if k in ("name", "kind", "backend", "model", "task", "launch", "price_hr", "status", "source_path")}
            if ep.source_path:
                try:
                    mi = modelinfo.inspect_local(ep.source_path, state.system().get("kind", "cpu"))
                    info["model_facts"] = {k: mi.get(k) for k in ("task_label", "model_type", "architectures", "formats")}
                except (ValueError, OSError):
                    pass
        convo = [{"role": m.get("role"), "content": str(m.get("content", ""))[:4000]}
                 for m in (side.get("messages") or [])[-24:] if m.get("role") in ("user", "assistant")]
        sides.append({"label": side.get("label", "A"), "endpoint": info, "metrics": side.get("metrics") or {},
                      "conversation": convo})
    if not any(s["conversation"] for s in sides):
        raise HelperError("Chat with a model first - the advice is based on the conversation.")
    facts = {"mode": "A/B comparison" if len(sides) > 1 else "single model",
             "settings": {k: body.get(k) for k in ("system_prompt", "temperature", "max_tokens")},
             "votes": body.get("votes"), "sides": sides, "machine": state.system_summary()}
    text = redact(json.dumps(facts, indent=1, default=str))
    if len(text) > 60_000:  # keep the newest turns
        text = text[:20_000] + "\n…\n" + text[-40_000:]
    note = str(body.get("question") or "").strip()[:1000]
    return [{"role": "user", "content": "Review this Playground session:\n```json\n" + text + "\n```"
             + (f"\n\nThe user asks: {note}" if note else "")}]
