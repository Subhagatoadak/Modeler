"""Gemini-powered quick analysis: "what must change to run this here" and capacity plans."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

SYSTEM = (
    "You are a senior ML infrastructure engineer. You give concrete, accurate, actionable advice "
    "about running, quantizing, fine-tuning and serving open-weight models on specific hardware. "
    "Be specific: name files, functions, flags, package versions and exact commands. "
    "If the data you were given is insufficient, say what is missing instead of guessing. Use Markdown."
)

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".cache", ".ipynb_checkpoints"}
TEXT_EXT = {".py", ".json", ".yaml", ".yml", ".toml", ".txt", ".md", ".sh", ".cfg", ".ini", ".jinja"}
WEIGHT_EXT = {".safetensors", ".gguf", ".bin", ".pt", ".pth", ".onnx", ".npz", ".h5", ".msgpack", ".model"}


class GeminiError(RuntimeError):
    pass


def generate(api_key: str, prompt: str, model: str = "gemini-2.5-flash", system: str = SYSTEM, timeout: float = 120) -> str:
    if not api_key:
        raise GeminiError("Add a Gemini API key in Settings (get one at aistudio.google.com/apikey).")
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3},
    }
    try:
        r = httpx.post(API.format(model=model), json=body, headers={"x-goog-api-key": api_key}, timeout=timeout)
    except httpx.HTTPError as exc:
        raise GeminiError(f"Could not reach Gemini: {exc}") from exc
    if r.status_code != 200:
        try:
            msg = r.json().get("error", {}).get("message", r.text)
        except ValueError:
            msg = r.text
        raise GeminiError(f"Gemini API error {r.status_code}: {msg[:400]}")
    data = r.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError):
        raise GeminiError(f"Gemini returned no content: {json.dumps(data)[:400]}")
    return "".join(p.get("text", "") for p in parts).strip()


def _contents(messages: list[dict]) -> list[dict]:
    """OpenAI-style [{"role": "user"|"assistant", "content"}] → Gemini contents (consecutive roles merged)."""
    out: list[dict] = []
    for m in messages:
        role = "model" if m.get("role") == "assistant" else "user"
        text = str(m.get("content") or "")
        if out and out[-1]["role"] == role:
            out[-1]["parts"][0]["text"] += "\n\n" + text
        else:
            out.append({"role": role, "parts": [{"text": text}]})
    return out


def _error(r: httpx.Response) -> GeminiError:
    try:
        msg = r.json().get("error", {}).get("message", r.text)
    except ValueError:
        msg = r.text
    return GeminiError(f"Gemini API error {r.status_code}: {msg[:400]}")


def chat(api_key: str, messages: list[dict], model: str = "gemini-2.5-flash", system: str = SYSTEM,
         json_mode: bool = False, timeout: float = 120, temperature: float | None = None,
         max_tokens: int | None = None) -> str:
    """One multi-turn completion. json_mode asks Gemini for a bare JSON object."""
    if not api_key:
        raise GeminiError("Add a Gemini API key in Settings (get one at aistudio.google.com/apikey).")
    cfg: dict = {"temperature": temperature if temperature is not None else (0.2 if json_mode else 0.4)}
    if max_tokens:
        cfg["maxOutputTokens"] = int(max_tokens)
    if json_mode:
        cfg["responseMimeType"] = "application/json"
    body = {"system_instruction": {"parts": [{"text": system}]}, "contents": _contents(messages), "generationConfig": cfg}
    try:
        r = httpx.post(API.format(model=model), json=body, headers={"x-goog-api-key": api_key}, timeout=timeout)
    except httpx.HTTPError as exc:
        raise GeminiError(f"Could not reach Gemini: {exc}") from exc
    if r.status_code != 200:
        raise _error(r)
    try:
        return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"]).strip()
    except (KeyError, IndexError, ValueError):
        raise GeminiError(f"Gemini returned no content: {r.text[:400]}")


def stream_chat(api_key: str, messages: list[dict], model: str = "gemini-2.5-flash", system: str = SYSTEM,
                timeout: float = 120):
    """Yield text pieces as Gemini writes them."""
    if not api_key:
        raise GeminiError("Add a Gemini API key in Settings (get one at aistudio.google.com/apikey).")
    url = API.format(model=model).replace(":generateContent", ":streamGenerateContent") + "?alt=sse"
    body = {"system_instruction": {"parts": [{"text": system}]}, "contents": _contents(messages),
            "generationConfig": {"temperature": 0.4}}
    try:
        with httpx.stream("POST", url, json=body, headers={"x-goog-api-key": api_key},
                          timeout=httpx.Timeout(15, read=timeout)) as r:
            if r.status_code != 200:
                r.read()
                raise _error(r)
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    parts = json.loads(line[5:])["candidates"][0]["content"]["parts"]
                except (ValueError, KeyError, IndexError):
                    continue
                text = "".join(p.get("text", "") for p in parts)
                if text:
                    yield text
    except httpx.HTTPError as exc:
        raise GeminiError(f"Could not reach Gemini: {exc}") from exc


def gather_local_context(path: str | Path, max_chars: int = 70_000) -> str:
    root = Path(path).expanduser()
    if root.is_file():
        return f"Single file: {root.name} ({root.stat().st_size / 1e9:.2f} GB)"
    listing, texts = [], []
    budget = max_chars
    files = []
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts) or not p.is_file():
            continue
        files.append(p)
    for p in files[:400]:
        listing.append(f"{p.relative_to(root)}  ({p.stat().st_size / 1e6:.1f} MB)")
    priority = sorted(
        (p for p in files if p.suffix in TEXT_EXT and p.stat().st_size < 400_000),
        key=lambda p: (
            0 if p.name == "config.json" else 1 if p.suffix == ".py" else 2 if p.name.startswith(("requirements", "README")) else 3,
            len(p.parts),
        ),
    )
    for p in priority:
        if p.name in ("tokenizer.json", "vocab.json", "merges.txt") or budget <= 0:
            continue
        limit = 12_000 if p.suffix == ".py" else 6_000
        try:
            content = p.read_text(errors="replace")[: min(limit, budget)]
        except OSError:
            continue
        budget -= len(content)
        texts.append(f"\n--- FILE: {p.relative_to(root)} ---\n{content}")
    return "FILES:\n" + "\n".join(listing) + "\n\nCONTENTS:" + "".join(texts)


def gather_repo_context(hf, repo: str) -> str:
    parts = []
    try:
        info = hf.model_info(repo)
        parts.append("MODEL INFO: " + json.dumps(info, default=str)[:3000])
    except httpx.HTTPError as exc:
        parts.append(f"(model info unavailable: {exc})")
    try:
        files = hf.list_files(repo)
        parts.append("FILES:\n" + "\n".join(f"{f['path']} ({(f['size'] or 0) / 1e6:.1f} MB)" for f in files[:300]))
        for name in ("config.json", "generation_config.json", "README.md"):
            if any(f["path"] == name for f in files):
                txt = hf.get_text(repo, name, limit=8000 if name == "README.md" else 6000)
                if txt:
                    parts.append(f"--- FILE: {name} ---\n{txt}")
        for f in [f for f in files if f["path"].endswith(".py")][:6]:
            txt = hf.get_text(repo, f["path"], limit=10_000)
            if txt:
                parts.append(f"--- FILE: {f['path']} ---\n{txt}")
    except httpx.HTTPError as exc:
        parts.append(f"(file listing unavailable: {exc})")
    return "\n\n".join(parts)


def run_here_prompt(system: dict, local_fit: dict | None, context: str, question: str = "") -> str:
    return f"""Analyse whether this model/code can run on my machine and exactly what to change.

## My machine
```json
{json.dumps(system, indent=1, default=str)}
```

## Pre-computed memory fit (estimates)
```json
{json.dumps(local_fit, indent=1, default=str)}
```

## Model / project
{context}

{f"## My extra question{chr(10)}{question}" if question else ""}

Respond with these sections:
## Verdict
One paragraph: can it run as-is? what will break (CUDA-only code, flash-attn, bitsandbytes, dtype, memory)?
## Changes needed
A table with columns File | Location (function/line) | Change | Why. Only reference files that exist above.
## Best runtime & quantization for this machine
Which runtime (MLX, llama.cpp, vLLM, transformers...), which precision/quant, expected tokens/sec and memory.
## Commands
Copy-pasteable shell commands (prefer `uv`/`uvx` for Python tools).
## Agent hand-off
Finish with a fenced code block with the language tag `agent-prompt` containing a precise, self-contained
instruction for a coding agent (Claude Code or Codex) working in the model folder to apply the code changes.
"""


def capacity_prompt(plan_result: dict, system: dict | None, question: str = "") -> str:
    slim = dict(plan_result)
    slim["options"] = plan_result.get("options", [])[:15]
    return f"""Help me choose and size hardware for this model and workload, primarily on RunPod.

## Capacity calculation (my estimates - check and correct them)
```json
{json.dumps(slim, indent=1, default=str)}
```

## My local machine
```json
{json.dumps(system, indent=1, default=str) if system else "unknown"}
```

{f"## My question{chr(10)}{question}" if question else ""}

Respond with these sections:
## Recommendation
Exact RunPod GPU type, GPU count, precision/quantization, secure vs community cloud, serving engine and key flags
(e.g. vLLM `--max-model-len`, `--gpu-memory-utilization`, `--tensor-parallel-size`), and estimated $/hour and $/month.
## Why this choice
## Sanity check of the estimates
Point out anything in my numbers that looks off (KV cache, MoE, context, throughput) and give corrected figures.
## Can my own machine do it?
## Scaling plan
When to add replicas or move up a GPU tier; autoscaling / serverless options.
## Cost savers
## Risks
"""


def extract_agent_prompt(markdown: str) -> str | None:
    m = re.search(r"```agent-prompt\s*\n(.*?)```", markdown, re.S)
    return m.group(1).strip() if m else None
