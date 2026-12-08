"""One-click deployment: local OpenAI-compatible servers and RunPod vLLM pods."""

from __future__ import annotations

import json
import re
import secrets
import socket
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from . import modelinfo, runpod
from .config import app_dir
from .jobs import JobRunner
from .util import which

BACKENDS = {
    "mlx": {"label": "MLX server", "platforms": ["apple"]},
    "llamacpp": {"label": "llama.cpp server", "platforms": ["apple", "cuda", "cpu"]},
    "vllm": {"label": "vLLM", "platforms": ["cuda"]},
    "ollama": {"label": "Ollama", "platforms": ["apple", "cuda", "cpu"]},
    "tasks": {"label": "Task server", "platforms": ["apple", "cuda", "cpu"]},
}

# Task server: one OpenAI-style server for the non-chat models mlx-lm / llama.cpp can't run
# (embeddings, rerankers, classifiers, encoder-decoder, vision-language, speech). Written to the app folder on launch.
TASK_SERVER = r'''
"""Modeler task server: serves one Hugging Face model with OpenAI-style routes chosen by --task."""
import argparse, base64, io, os, sys, time, uuid
import torch, uvicorn
from fastapi import FastAPI, HTTPException, Request

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--port", type=int, required=True); ap.add_argument("--task", required=True)
args = ap.parse_args()
task = args.task
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"loading {args.model} as {task} on {device}", flush=True)
info = {}
if task == "embeddings":
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device=device)
    info["dimensions"] = model.get_sentence_embedding_dimension()
elif task == "reranker":
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(args.model, device=device)
elif task == "classifier" and os.path.exists(os.path.join(args.model, "modeler_head.json")):
    sys.path.insert(0, args.model)  # a neural-network head trained in Modeler (Train → Neural network head)
    from modeler_head import Predictor
    _pred = Predictor(args.model, device)
    info["head"] = {k: _pred.spec.get(k) for k in ("task", "labels", "metrics")}

    def model(texts, top_k=3):
        return _pred.predict([texts], top_k=top_k)[0] if isinstance(texts, str) else _pred.predict(texts, top_k=top_k)
else:
    from transformers import pipeline
    kind = {"classifier": "text-classification", "seq2seq": "text2text-generation", "speech": "automatic-speech-recognition",
            "vision-chat": "image-text-to-text"}[task]
    model = pipeline(kind, model=args.model, device=device if device != "mps" or task != "speech" else "cpu")
print(f"ready: {args.name} ({task})", flush=True)
app = FastAPI()


def ok(text_or_list, name="input"):
    items = [text_or_list] if isinstance(text_or_list, str) else text_or_list
    if not isinstance(items, list) or not items or not all(isinstance(t, str) for t in items):
        raise HTTPException(400, f"{name} must be a string or a list of strings")
    return items


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": args.name, "object": "model", "owned_by": "modeler", "task": task, **info}]}


@app.post("/v1/embeddings")
def embeddings(body: dict):
    if task != "embeddings":
        raise HTTPException(400, f"this endpoint serves a {task} model, not an embedding model")
    texts = ok(body.get("input"))
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=32, convert_to_numpy=True)
    n = sum(len(model.tokenizer.tokenize(t)) for t in texts)
    return {"object": "list", "model": args.name, "usage": {"prompt_tokens": n, "total_tokens": n},
            "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vecs)]}


@app.post("/v1/rerank")
def rerank(body: dict):
    if task != "reranker":
        raise HTTPException(400, f"this endpoint serves a {task} model, not a reranker")
    q, docs = body.get("query"), ok(body.get("documents"), "documents")
    scores = model.predict([(q, d) for d in docs]).tolist()
    order = sorted(range(len(docs)), key=lambda i: -scores[i])[: body.get("top_n") or len(docs)]
    return {"model": args.name, "results": [{"index": i, "relevance_score": scores[i], "document": docs[i]} for i in order]}


@app.post("/v1/classify")
def classify(body: dict):
    if task != "classifier":
        raise HTTPException(400, f"this endpoint serves a {task} model, not a classifier")
    texts = ok(body.get("input"))
    return {"model": args.name, "data": [{"index": i, "labels": r if isinstance(r, list) else [r]}
                                           for i, r in enumerate(model(texts, top_k=body.get("top_k", 3)))]}


@app.post("/v1/audio/transcriptions")
async def transcribe(request: Request):
    if task != "speech":
        raise HTTPException(400, f"this endpoint serves a {task} model, not a speech model")
    form = await request.form()
    f = form.get("file")
    if f is None:
        raise HTTPException(400, "send the audio as multipart field 'file'")
    out = model(await f.read(), return_timestamps=True)
    return {"text": out["text"]}


def last_user(messages):
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content")
    raise HTTPException(400, "no user message")


@app.post("/v1/chat/completions")
def chat(body: dict):
    msgs = body.get("messages") or []
    max_new = int(body.get("max_tokens") or 256)
    if task == "seq2seq":
        prompt = last_user(msgs)
        prompt = prompt if isinstance(prompt, str) else " ".join(p.get("text", "") for p in prompt if isinstance(p, dict))
        text = model(prompt, max_new_tokens=max_new)[0]["generated_text"]
    elif task == "vision-chat":
        conv = []
        for m in msgs:
            c = m.get("content")
            parts = [{"type": "text", "text": c}] if isinstance(c, str) else []
            for p in c if isinstance(c, list) else []:
                if p.get("type") == "image_url":
                    parts.append({"type": "image", "url": p["image_url"]["url"]})
                elif p.get("type") == "text":
                    parts.append({"type": "text", "text": p["text"]})
            conv.append({"role": m.get("role", "user"), "content": parts})
        out = model(text=conv, max_new_tokens=max_new, return_full_text=False)
        text = out[0]["generated_text"] if isinstance(out[0]["generated_text"], str) else out[0]["generated_text"][-1]["content"]
    elif task == "classifier":
        prompt = last_user(msgs)
        labels = model(prompt if isinstance(prompt, str) else str(prompt), top_k=3)
        text = "\n".join(f"{l['label']}: {l['score']:.3f}" for l in labels)
    else:
        raise HTTPException(400, f"chat is not available for a {task} model - use its own route")
    reply = {"id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion", "created": int(time.time()),
             "model": args.name, "choices": [{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": text}}]}
    if body.get("stream"):  # one chunk is enough for OpenAI clients and the Playground
        from fastapi.responses import StreamingResponse
        import json
        chunk = {**reply, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": text}}]}
        return StreamingResponse(iter([f"data: {json.dumps(chunk)}\n\n", "data: [DONE]\n\n"]), media_type="text/event-stream")
    return reply


uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
'''
TASK_PACKAGES = {"embeddings": ["sentence-transformers"], "reranker": ["sentence-transformers"],
                 "classifier": ["transformers", "torch"], "seq2seq": ["transformers", "torch", "sentencepiece"],
                 "speech": ["transformers", "torch", "python-multipart"],
                 "vision-chat": ["transformers", "torch", "pillow", "accelerate"]}
TASKS = tuple(TASK_PACKAGES)

# log lines that mean the server is up but can never answer (e.g. mlx-lm loading an unsupported architecture)
FATAL_LOG = re.compile(r"(generation thread died|Model type \S+ not supported|is not supported|CUDA out of memory|"
                       r"OutOfMemoryError|out of memory|Failed to load model|failed to load model|error loading model|"
                       r"No such file or directory|KeyError: |ValueError: |RuntimeError: )")


def explain_failure(lines: list[str], task: str = "chat") -> str:
    """One readable sentence from a server log."""
    text = "\n".join(lines[-400:])
    m = re.search(r"Model type (\S+) not supported", text)
    if m:
        kind = "an embedding model" if m.group(1) in modelinfo.EMBED_TYPES else f"a '{m.group(1)}' model"
        return (f"MLX can't load {kind} (model type '{m.group(1)}' is not supported by mlx-lm)"
                + (" - relaunch it with the Task server engine" if m.group(1) in modelinfo.EMBED_TYPES else ""))
    if re.search(r"out of memory|OutOfMemory", text, re.I):
        return "ran out of memory - use a smaller/quantized model or a shorter context"
    for line in reversed(lines[-400:]):
        if FATAL_LOG.search(line):
            return line.strip()[:240]
    return "the server is up but could not answer a test request - see logs"


@dataclass
class Endpoint:
    id: str
    name: str
    kind: str  # local | runpod | custom | group (load-balanced replicas) | job (RunPod pod running a batch job)
    base_url: str  # .../v1
    model: str = ""
    api_key: str = ""
    status: str = "starting"  # starting, ready, error, stopped
    backend: str = ""
    job_id: str | None = None
    pod_id: str | None = None
    detail: str = ""
    created: float = field(default_factory=time.time)
    price_hr: float | None = None
    members: list[str] = field(default_factory=list)  # replica endpoint ids (kind == "group")
    group: str | None = None  # owning group id (replica endpoints)
    launch: dict = field(default_factory=dict)  # RunPod launch parameters (to add replicas later)
    idle_stop_min: int = 0  # terminate after this many idle minutes (0 = never)
    autoscale: dict = field(default_factory=dict)  # {"enabled", "min", "max", "target"} for groups
    expected: dict = field(default_factory=dict)  # planner prediction handed over from Analyze & Plan
    source_path: str = ""  # local model path (local endpoints)
    ready_at: float | None = None
    last_used: float | None = None
    metrics: dict = field(default_factory=dict)  # last vLLM metrics snapshot
    task: str = "chat"  # chat | embeddings | reranker | classifier | seq2seq | vision-chat | speech

    def spent(self, now: float | None = None, since: float = 0.0) -> float:
        """USD billed so far for this pod (RunPod bills from creation until termination)."""
        if self.kind not in ("runpod", "job") or not self.price_hr:
            return 0.0
        start = max(self.created, since)
        return max(0.0, (now or time.time()) - start) / 3600 * self.price_hr

    def public(self) -> dict:
        d = asdict(self)
        d["api_key"] = bool(self.api_key)
        d["spent"] = self.spent()
        return d


MAX_REPLICAS = 32
AUTOSCALE_COOLDOWN = 600  # seconds after a scale action before the next one (pods take minutes to boot)
AUTOSCALE_DOWN_AFTER = 900  # sustained low load before removing a replica


class BudgetError(RuntimeError):
    pass


def month_start(now: float) -> float:
    t = time.localtime(now)
    return time.mktime((t.tm_year, t.tm_mon, 1, 0, 0, 0, 0, 0, -1))


def parse_vllm_metrics(text: str) -> dict:
    """Sum the vLLM gauges/counters we need across label sets."""
    want = {"vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting",
            "vllm:request_success_total": "requests_total"}
    out = {"running": 0.0, "waiting": 0.0, "requests_total": 0.0}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in want:
            try:
                out[want[name]] += float(line.rsplit(" ", 1)[1])
            except (ValueError, IndexError):
                pass
    return out


class SpendLedger:
    """USD spent on pods that have already been terminated, per calendar month."""

    def __init__(self, path: Path):
        self.path = path
        try:
            self.months: dict[str, float] = json.loads(path.read_text())
        except (OSError, ValueError):
            self.months = {}

    def add(self, usd: float, now: float | None = None) -> None:
        if usd <= 0:
            return
        k = time.strftime("%Y-%m", time.localtime(now or time.time()))
        self.months[k] = self.months.get(k, 0.0) + usd
        self.path.write_text(json.dumps(self.months, indent=1))

    def month_total(self, now: float | None = None) -> float:
        return self.months.get(time.strftime("%Y-%m", time.localtime(now or time.time())), 0.0)


def free_port(start: int = 8800) -> int:
    for port in range(start, start + 200):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port")


def pick_gguf(path: Path) -> Path | None:
    if path.is_file() and path.suffix == ".gguf":
        return path
    files = sorted(path.glob("*.gguf"))
    firsts = [f for f in files if "-00001-of-" in f.name]
    return (firsts or files or [None])[0]


def detect_backend(path: str, system_kind: str) -> str:
    """Best engine for this model on this machine (looks at what kind of model it is first)."""
    p = Path(path).expanduser()
    if p.exists():
        try:
            info = modelinfo.inspect_local(str(p), system_kind)
        except ValueError:
            info = None
        if info and info["task"] != "chat":
            if info["recommended"]:
                return info["recommended"]
            raise ValueError(f"{info['task_label']}: {next(iter(info['engines'].values()))['why']}")
    gguf = pick_gguf(p) if p.exists() else None
    if gguf and (p.is_file() or not (p / "config.json").exists()):
        return "llamacpp"
    if system_kind == "apple":
        return "mlx"
    if system_kind == "cuda":
        return "vllm"
    if gguf:
        return "llamacpp"
    raise ValueError("No GPU detected - quantize this model to GGUF first, then serve it with llama.cpp.")


def local_command(backend: str, path: str, port: int, ctx: int, name: str, task: str = "chat") -> tuple[list[str], str, str]:
    """Returns (command, base_url, model_name)."""
    p = Path(path).expanduser()
    base = f"http://127.0.0.1:{port}/v1"
    if backend == "tasks":
        if task not in TASKS:
            raise ValueError(f"the task server runs {', '.join(TASKS)} models - this one is '{task}'")
        script = app_dir() / "task_server.py"
        script.write_text(TASK_SERVER.lstrip())
        withs = [x for pkg in ["fastapi", "uvicorn", *TASK_PACKAGES[task]] for x in ("--with", pkg)]
        return (["uv", "run", "--no-project", "--python", "3.12", *withs, "python", str(script), "--model", str(p),
                 "--name", name, "--port", str(port), "--task", task], base, name)
    if backend == "mlx":
        return (["uvx", "--python", "3.12", "--from", "mlx-lm", "mlx_lm.server", "--model", str(p),
                 "--host", "127.0.0.1", "--port", str(port)], base, str(p))
    if backend == "llamacpp":
        gguf = pick_gguf(p)
        if not gguf:
            raise ValueError("no .gguf file found - quantize to GGUF first")
        binary = which("llama-server") or "llama-server"
        return ([binary, "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-ngl", "999",
                 *(["--embedding", "--pooling", "mean"] if task == "embeddings" else [])], base, gguf.stem)
    if backend == "vllm":
        return (["uvx", "--python", "3.12", "vllm", "serve", str(p), "--host", "127.0.0.1", "--port", str(port),
                 "--max-model-len", str(ctx)], base, str(p))
    if backend == "ollama":
        gguf = pick_gguf(p)
        if not gguf:
            raise ValueError("Ollama import needs a .gguf file - quantize to GGUF first")
        modelfile = gguf.parent / "Modelfile"
        modelfile.write_text(f"FROM {gguf}\nPARAMETER num_ctx {ctx}\n")
        binary = which("ollama") or "ollama"
        return [binary, "create", name, "-f", str(modelfile)], "http://127.0.0.1:11434/v1", name
    raise ValueError(f"unknown backend {backend}")


class _SmokeFailed(Exception):
    pass


class IncompatibleModel(ValueError):
    def __init__(self, msg: str, suggested: str | None = None):
        super().__init__(msg)
        self.suggested = suggested


class EndpointRegistry:
    def __init__(self, jobs: JobRunner, path: Path | None = None):
        self.jobs = jobs
        self.path = path or app_dir() / "endpoints.json"
        self.endpoints: dict[str, Endpoint] = {}
        self.ledger = SpendLedger(self.path.with_name("spend.json"))
        self.events: list[dict] = []
        self._lock = threading.Lock()
        try:
            for d in json.loads(self.path.read_text()):
                ep = Endpoint(**d)
                if ep.kind != "local":
                    ep.status = "starting" if ep.kind == "runpod" else ep.status
                    self.endpoints[ep.id] = ep
        except (OSError, ValueError, TypeError):
            pass
        self._rr: dict[str, int] = {}
        for ep in list(self.endpoints.values()):
            if ep.kind not in ("group", "job"):  # job pods are watched by CloudRunner
                self._watch(ep)

    def _save(self) -> None:
        with self._lock:
            data = [asdict(e) for e in self.endpoints.values() if e.kind != "local"]
        self.path.write_text(json.dumps(data, indent=1))
        self.path.chmod(0o600)

    def list(self) -> list[dict]:
        out = []
        for e in sorted(self.endpoints.values(), key=lambda e: e.created, reverse=True):
            if e.group and e.group in self.endpoints:
                continue  # replicas are shown inside their group
            if e.kind == "job":
                continue  # batch-job pods are not chat endpoints
            if e.kind == "group":
                self._refresh_group(e)
                d = e.public()
                d["replicas"] = [self.endpoints[m].public() for m in e.members if m in self.endpoints]
                d["spent"] = sum(r["spent"] for r in d["replicas"])
                out.append(d)
            else:
                out.append(e.public())
        return out

    def _refresh_group(self, g: Endpoint) -> None:
        members = [self.endpoints[m] for m in g.members if m in self.endpoints]
        ready = [m for m in members if m.status == "ready"]
        g.status = "ready" if ready else ("error" if members and all(m.status == "error" for m in members) else "starting")
        if ready and not g.model:
            g.model = ready[0].model
        g.detail = f"{len(ready)}/{len(members)} replicas ready · round-robin load balancing"

    def route(self, ep_id: str) -> Endpoint:
        """Endpoint to send a request to: groups round-robin over their ready replicas."""
        ep = self.get(ep_id)
        if ep.kind != "group":
            ep.last_used = time.time()
            return ep
        ready = [self.endpoints[m] for m in ep.members if m in self.endpoints and self.endpoints[m].status == "ready"]
        if not ready:
            raise RuntimeError("no replica of this deployment is ready yet - try again in a minute")
        i = self._rr.get(ep.id, 0)
        self._rr[ep.id] = i + 1
        chosen = ready[i % len(ready)]
        chosen.last_used = ep.last_used = time.time()
        return chosen

    def get(self, ep_id: str) -> Endpoint:
        ep = self.endpoints.get(ep_id)
        if not ep:
            raise KeyError(ep_id)
        return ep

    def add_custom(self, name: str, base_url: str, model: str = "", api_key: str = "") -> Endpoint:
        base_url = base_url.rstrip("/")
        if not re.match(r"^https?://", base_url):
            raise ValueError("base URL must start with http:// or https://")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        ep = Endpoint(id=uuid.uuid4().hex[:10], name=name or base_url, kind="custom", base_url=base_url,
                      model=model, api_key=api_key, backend="openai")
        self.endpoints[ep.id] = ep
        self._save()
        self._watch(ep)
        return ep

    def launch_local(self, path: str, backend: str, system_kind: str, port: int | None = None, ctx: int = 8192,
                     force: bool = False) -> Endpoint:
        """Start a local server. Refuses engine/model pairs known not to work (e.g. an embedding model on mlx-lm)
        unless force=True."""
        try:
            info = modelinfo.inspect_local(path, system_kind)
        except ValueError:
            info = None
        backend = backend if backend and backend != "auto" else detect_backend(path, system_kind)
        task = (info or {}).get("task", "chat")
        verdict = (info or {}).get("engines", {}).get(backend)
        if verdict and verdict["ok"] is False and not force:
            alt = (info or {}).get("recommended")
            raise IncompatibleModel(f"{BACKENDS[backend]['label']} can't run this {info['task_label'].lower()}: {verdict['why']}."
                                    + (f" Use {BACKENDS[alt]['label']} instead." if alt else ""), alt)
        task = task if backend == "tasks" or task == "embeddings" else "chat"
        port = port or free_port()
        name = re.sub(r"[^a-z0-9._-]", "-", Path(path).stem.lower())[:40] or "model"
        cmd, base, model = local_command(backend, path, port, ctx, name, task)
        ep = Endpoint(id=uuid.uuid4().hex[:10], name=name, kind="local", base_url=base, model=model, backend=backend,
                      source_path=str(Path(path).expanduser()), launch={"backend": backend, "ctx": ctx, "port": port},
                      task=task)
        job = self.jobs.start("serve", f"Serve {name} ({BACKENDS[backend]['label']})", cmd,
                              cwd=str(Path(path).expanduser().parent), meta={"endpoint": ep.id})
        ep.job_id = job.id
        self.endpoints[ep.id] = ep
        self._watch(ep)
        return ep

    # ------------------------------------------------------------------ RunPod
    def launch_runpod(self, api_key: str, *, model: str, gpu_type_id: str, gpu_count: int, max_model_len: int,
                      hf_token: str, cloud_type: str, quantization: str | None, price_hr: float | None,
                      volume_gb: int = 100, replicas: int = 1, idle_stop_min: int = 0, budget: float = 0.0,
                      expected: dict | None = None) -> Endpoint:
        """Create `replicas` identical vLLM pods. More than one is returned as a load-balanced group.

        `price_hr` is the total for all replicas. `budget` (USD/month, 0 = none) blocks launches that the
        remaining budget cannot pay for even one hour.
        """
        replicas = max(1, min(int(replicas), MAX_REPLICAS))
        self.check_budget(budget, price_hr or 0)
        key = secrets.token_urlsafe(24)
        name = "modeler-" + re.sub(r"[^a-z0-9-]", "-", model.split("/")[-1].lower())[:30]
        launch = {"model": model, "gpu_type_id": gpu_type_id, "gpu_count": gpu_count, "max_model_len": max_model_len,
                  "cloud_type": cloud_type, "quantization": quantization, "volume_gb": volume_gb,
                  "pod_price_hr": (price_hr / replicas) if price_hr else None, "name": name}
        group = Endpoint(id=uuid.uuid4().hex[:10], name=name, kind="group", base_url="", model=model, api_key=key,
                         backend="vllm", price_hr=price_hr, launch=launch, idle_stop_min=idle_stop_min,
                         expected=expected or {}) if replicas > 1 else None
        created = self._create_pods(api_key, hf_token, launch, key, replicas, group.id if group else None,
                                    numbered=bool(group))
        if group:
            group.members = [ep.id for ep in created]
            group.detail = f"{replicas} replicas · {gpu_count}x {gpu_type_id} each"
            self.endpoints[group.id] = group
        else:
            created[0].launch, created[0].idle_stop_min, created[0].expected = launch, idle_stop_min, expected or {}
        self._save()
        return group or created[0]

    def _create_pods(self, api_key: str, hf_token: str, launch: dict, key: str, count: int, group_id: str | None,
                     numbered: bool, first_index: int = 1) -> list[Endpoint]:
        created: list[Endpoint] = []
        try:
            for i in range(count):
                pod_name = f"{launch['name']}-{first_index + i}" if numbered else launch["name"]
                pod = runpod.create_vllm_pod(
                    api_key, name=pod_name, model=launch["model"], gpu_type_id=launch["gpu_type_id"],
                    gpu_count=launch["gpu_count"], max_model_len=launch["max_model_len"], vllm_api_key=key,
                    hf_token=hf_token, cloud_type=launch["cloud_type"], quantization=launch["quantization"],
                    volume_gb=launch["volume_gb"],
                )
                pod_id = pod.get("id")
                if not pod_id:
                    raise runpod.RunPodError(f"unexpected response: {str(pod)[:300]}")
                created.append(Endpoint(
                    id=uuid.uuid4().hex[:10], name=pod_name, kind="runpod", base_url=runpod.proxy_url(pod_id),
                    model=launch["model"], api_key=key, backend="vllm", pod_id=pod_id, price_hr=launch["pod_price_hr"],
                    group=group_id,
                    detail=f"{launch['gpu_count']}x {launch['gpu_type_id']} · booting (image pull + model download can take 5-20 min)"))
        except Exception:
            for ep in created:  # don't leave half a deployment running (and billing)
                try:
                    runpod.terminate_pod(api_key, ep.pod_id)
                    self.ledger.add(ep.spent())
                except Exception:
                    pass
            raise
        for ep in created:
            self.endpoints[ep.id] = ep
            self._watch(ep)
        return created

    def scale(self, ep_id: str, replicas: int, api_key: str, hf_token: str = "", budget: float = 0.0,
              reason: str = "manual") -> Endpoint:
        """Grow or shrink a RunPod deployment to `replicas` pods. A single pod becomes a group when it grows."""
        ep = self.get(ep_id)
        replicas = max(1, min(int(replicas), MAX_REPLICAS))
        if ep.kind == "runpod" and not ep.group:
            if replicas == 1:
                return ep
            ep = self.ensure_group(ep_id)
        if ep.kind != "group":
            raise ValueError("only RunPod deployments can be scaled")
        members = [self.endpoints[m] for m in ep.members if m in self.endpoints]
        launch = ep.launch
        per_pod = launch.get("pod_price_hr") or 0
        if replicas > len(members):
            add = replicas - len(members)
            self.check_budget(budget, per_pod * add)
            taken = {m.name for m in members}
            first = 1
            while f"{launch['name']}-{first}" in taken:
                first += 1
            new = []
            for _ in range(add):  # fill numbering gaps one by one so names stay unique
                new += self._create_pods(api_key, hf_token, launch, ep.api_key, 1, ep.id, True, first)
                taken.add(new[-1].name)
                while f"{launch['name']}-{first}" in taken:
                    first += 1
            ep.members += [m.id for m in new]
        elif replicas < len(members):
            # remove pods that are not serving yet first, then the newest ones
            order = sorted(members, key=lambda m: (m.status == "ready", -m.created))
            for m in order[: len(members) - replicas]:
                self._stop_pod(m, api_key)
                ep.members.remove(m.id)
        ep.price_hr = per_pod * len(ep.members) if per_pod else ep.price_hr
        ep.autoscale["last_scale"] = time.time()
        self._event(f"{ep.name}: scaled to {len(ep.members)} replica(s) ({reason})")
        self._save()
        return ep

    def ensure_group(self, ep_id: str) -> Endpoint:
        """Wrap a single RunPod pod in a one-member group so it can gain replicas."""
        ep = self.get(ep_id)
        if ep.kind == "group":
            return ep
        if ep.group:
            return self.get(ep.group)
        if ep.kind != "runpod":
            raise ValueError("only RunPod deployments can be scaled")
        if not ep.launch:
            raise ValueError("this pod was created before scaling was supported - deploy it again to scale")
        group = Endpoint(id=uuid.uuid4().hex[:10], name=ep.name, kind="group", base_url="", model=ep.model,
                         api_key=ep.api_key, backend="vllm", price_hr=ep.price_hr, launch=dict(ep.launch),
                         idle_stop_min=ep.idle_stop_min, expected=ep.expected, members=[ep.id], created=ep.created,
                         last_used=ep.last_used)
        ep.group, ep.launch, ep.idle_stop_min = group.id, {}, 0
        self.endpoints[group.id] = group
        self._save()
        return group

    def stop(self, ep_id: str, runpod_key: str = "", reason: str = "") -> None:
        ep = self.get(ep_id)
        if ep.kind == "group":
            errors = []
            for m in list(ep.members):
                if m in self.endpoints:
                    try:
                        self._stop_pod(self.endpoints[m], runpod_key)
                    except Exception as exc:
                        errors.append(f"{self.endpoints.get(m, ep).name}: {exc}")
            if errors:
                self._save()
                raise runpod.RunPodError("; ".join(errors))
            self.endpoints.pop(ep_id, None)
            if reason:
                self._event(f"{ep.name}: stopped - {reason}")
            self._save()
            return
        if ep.kind == "local" and ep.job_id:
            try:
                self.jobs.cancel(ep.job_id)
            except KeyError:
                pass
        if ep.kind in ("runpod", "job") and ep.pod_id:
            self._stop_pod(ep, runpod_key)
            if reason:
                self._event(f"{ep.name}: stopped - {reason}")
            return
        ep.status = "stopped"
        self.endpoints.pop(ep_id, None)
        self._save()

    def relaunch(self, ep_id: str, changes: dict, *, runpod_key: str = "", hf_token: str = "", system_kind: str = "cpu",
                 budget: float = 0.0, gpu_price: float | None = None) -> Endpoint:
        """Stop an endpoint and start it again with some launch settings changed (used by "Fix with AI").

        `gpu_price` is the per-GPU $/hr of the new GPU type (RunPod), used for spend tracking.
        """
        ep = self.get(ep_id)
        if ep.kind == "local":
            if not ep.source_path:
                raise ValueError("this server was started before Modeler remembered its settings - launch it again from Deploy")
            launch = {**{"backend": ep.backend, "ctx": 8192}, **(ep.launch or {}), **changes}
            self.stop(ep_id, reason="relaunching with new settings")
            return self.launch_local(ep.source_path, launch["backend"], system_kind, None, int(launch["ctx"]))
        if ep.kind not in ("runpod", "group"):
            raise ValueError("only local servers and RunPod deployments can be relaunched")
        launch = {**ep.launch, **changes}
        if not launch.get("model"):
            raise ValueError("launch settings unknown - deploy it again from the Deploy page")
        replicas = len(self.members_of(ep)) or 1
        per_gpu = gpu_price if gpu_price else ((ep.launch.get("pod_price_hr") or 0) / max(1, ep.launch.get("gpu_count", 1)))
        price = per_gpu * int(launch["gpu_count"]) * replicas if per_gpu else None
        self.stop(ep_id, runpod_key, reason="relaunching with new settings")
        return self.launch_runpod(runpod_key, model=launch["model"], gpu_type_id=launch["gpu_type_id"],
                                  gpu_count=int(launch["gpu_count"]), max_model_len=int(launch["max_model_len"]),
                                  hf_token=hf_token, cloud_type=launch.get("cloud_type", "SECURE"),
                                  quantization=launch.get("quantization"), price_hr=price,
                                  volume_gb=int(launch.get("volume_gb", 100)), replicas=replicas,
                                  idle_stop_min=ep.idle_stop_min, budget=budget, expected=ep.expected or None)

    def _stop_pod(self, ep: Endpoint, runpod_key: str) -> None:
        runpod.terminate_pod(runpod_key, ep.pod_id)
        self.ledger.add(ep.spent())
        ep.status = "stopped"
        self.endpoints.pop(ep.id, None)
        self._save()

    # ------------------------------------------------------------------ cost guard
    def running_pods(self) -> list[Endpoint]:
        return [e for e in self.endpoints.values() if e.kind in ("runpod", "job")]

    def job_pods(self) -> list[Endpoint]:
        return [e for e in self.endpoints.values() if e.kind == "job"]

    def add_job_pod(self, ep: Endpoint) -> None:
        self.endpoints[ep.id] = ep
        self._save()

    def month_spend(self, now: float | None = None) -> float:
        now = now or time.time()
        start = month_start(now)
        return self.ledger.month_total(now) + sum(e.spent(now, since=start) for e in self.running_pods())

    def budget_status(self, budget: float, now: float | None = None) -> dict:
        now = now or time.time()
        spent = self.month_spend(now)
        burn = sum(e.price_hr or 0 for e in self.running_pods())
        left = max(0.0, budget - spent) if budget else None
        return {"budget": budget, "spent": spent, "burn_hr": burn, "remaining": left,
                "hours_left": (left / burn) if (budget and burn) else None, "month": time.strftime("%Y-%m", time.localtime(now)),
                "running_pods": len(self.running_pods())}

    def check_budget(self, budget: float, extra_price_hr: float) -> None:
        if not budget:
            return
        st = self.budget_status(budget)
        if st["spent"] >= budget:
            raise BudgetError(f"Monthly budget of ${budget:.0f} is used up (${st['spent']:.2f} spent this month). "
                              "Raise it in Settings to launch more pods.")
        if st["spent"] + (st["burn_hr"] + extra_price_hr) * 1.0 > budget:
            raise BudgetError(f"Only ${budget - st['spent']:.2f} of your ${budget:.0f} monthly budget is left - not enough "
                              f"for one hour at ${st['burn_hr'] + extra_price_hr:.2f}/hr. Raise it in Settings.")

    def _event(self, text: str) -> None:
        self.events.append({"t": time.time(), "text": text})
        del self.events[:-50]

    def deployments(self) -> list[Endpoint]:
        """Top-level RunPod deployments: groups and pods that are not part of a group."""
        return [e for e in self.endpoints.values() if e.kind == "group" or (e.kind == "runpod" and not e.group)]

    def members_of(self, ep: Endpoint) -> list[Endpoint]:
        return [self.endpoints[m] for m in ep.members if m in self.endpoints] if ep.kind == "group" else [ep]

    def start_monitor(self, settings, interval: float = 30.0) -> None:
        """Background loop: pod metrics, idle auto-stop, the monthly budget cap and autoscaling."""
        def loop():
            while True:
                time.sleep(interval)
                try:
                    self.tick(settings)
                except Exception as exc:  # never let the guard die
                    self._event(f"monitor error: {exc}")
        threading.Thread(target=loop, daemon=True, name="endpoint-monitor").start()

    def tick(self, settings, now: float | None = None) -> None:
        now = now or time.time()
        key = settings.get("runpod_api_key")
        for ep in self.job_pods():  # safety net: a batch job may never run longer than its limit
            max_h = float(ep.launch.get("max_hours") or 0)
            if max_h and now - ep.created >= max_h * 3600:
                try:
                    self.stop(ep.id, key, reason=f"job ran past its {max_h:g} h limit")
                except Exception as exc:
                    self._event(f"{ep.name}: could not stop: {exc}")
        for ep in self.running_pods():
            if ep.status != "ready" or ep.kind == "job":
                continue
            m = self.fetch_metrics(ep)
            if m is None:
                continue
            prev = ep.metrics.get("requests_total")
            if m.get("running", 0) > 0 or m.get("waiting", 0) > 0 or (prev is not None and m.get("requests_total", 0) > prev):
                ep.last_used = now
            ep.metrics = m
        budget = float(settings.get("monthly_budget") or 0)
        if budget and settings.get("budget_auto_stop", True) and self.running_pods() and self.month_spend(now) >= budget:
            for d in self.deployments() + self.job_pods():
                try:
                    self.stop(d.id, key, reason=f"monthly budget of ${budget:.0f} reached")
                except Exception as exc:
                    self._event(f"{d.name}: could not stop for the budget cap: {exc}")
            return
        for d in self.deployments():
            members = self.members_of(d)
            ready = [m for m in members if m.status == "ready"]
            if d.idle_stop_min and ready:
                last = max((m.last_used or m.ready_at or now) for m in ready)
                last = max(last, d.last_used or 0)
                if now - last >= d.idle_stop_min * 60:
                    try:
                        self.stop(d.id, key, reason=f"idle for {d.idle_stop_min} min")
                    except Exception as exc:
                        self._event(f"{d.name}: idle auto-stop failed: {exc}")
                    continue
            if d.kind == "group" and d.autoscale.get("enabled"):
                self._autoscale(d, members, ready, settings, now)

    def _autoscale(self, g: Endpoint, members: list[Endpoint], ready: list[Endpoint], settings, now: float) -> None:
        a = g.autoscale
        lo, hi = max(1, int(a.get("min", 1))), max(1, int(a.get("max", 4)))
        target = max(1, int(a.get("target", 16)))  # concurrent requests one replica should carry
        if len(ready) < len(members) or now - a.get("last_scale", 0) < AUTOSCALE_COOLDOWN:
            return  # pods still booting, or we just scaled
        running = sum(m.metrics.get("running", 0) for m in ready)
        waiting = sum(m.metrics.get("waiting", 0) for m in ready)
        want = len(members)
        if (waiting > 0 or running > 0.9 * target * len(ready)) and len(members) < hi:
            want += 1
            a.pop("low_since", None)
        elif len(members) > lo and running < 0.4 * target * (len(ready) - 1):
            a.setdefault("low_since", now)
            if now - a["low_since"] >= AUTOSCALE_DOWN_AFTER:
                want -= 1
                a.pop("low_since", None)
        else:
            a.pop("low_since", None)
        want = max(lo, min(hi, want))
        if want != len(members):
            try:
                self.scale(g.id, want, settings.get("runpod_api_key"), settings.get("hf_token"),
                           float(settings.get("monthly_budget") or 0), reason=f"autoscale: {running} running, {waiting} queued")
            except Exception as exc:
                a["last_scale"] = now  # back off before trying again
                self._event(f"{g.name}: autoscale failed: {exc}")

    @staticmethod
    def fetch_metrics(ep: Endpoint) -> dict | None:
        """vLLM's Prometheus metrics (served without the API key at the pod root)."""
        root = ep.base_url[:-3] if ep.base_url.endswith("/v1") else ep.base_url
        try:
            r = httpx.get(f"{root}/metrics", timeout=5)
            if r.status_code != 200:
                return None
        except httpx.HTTPError:
            return None
        return parse_vllm_metrics(r.text)

    # ------------------------------------------------------------------ health
    def _smoke(self, ep: Endpoint, headers: dict) -> bool:
        """A real (tiny) request: a server can list models yet be unable to answer (e.g. its model failed to load)."""
        if ep.kind not in ("local", "runpod") or ep.task == "speech":
            return True
        ep.detail = "loading the model and sending a test request…"
        routes = {"embeddings": ("/embeddings", {"input": "hello"}),
                  "reranker": ("/rerank", {"query": "hi", "documents": ["hello"]}),
                  "classifier": ("/classify", {"input": "hello"})}
        path, body = routes.get(ep.task, ("/chat/completions", {"model": ep.model or "default", "max_tokens": 1,
                                                                 "messages": [{"role": "user", "content": "hi"}]}))
        if ep.task == "embeddings" and ep.backend == "llamacpp":
            body = {"input": "hello", "model": ep.model or "default"}
        try:
            r = httpx.post(f"{ep.base_url}{path}", json=body, headers=headers, timeout=httpx.Timeout(10, read=25))
        except httpx.TimeoutException:
            return False  # still loading (big models load lazily on the first request); try again
        except httpx.HTTPError:
            return False
        if r.status_code == 200:
            return True
        if r.status_code in (400, 404, 422, 500, 501):
            ep.status, ep.detail = "error", f"test request failed (HTTP {r.status_code}): {r.text[:200]}"
            raise _SmokeFailed()
        return False

    def _watch(self, ep: Endpoint) -> None:
        threading.Thread(target=self._health_loop, args=(ep,), daemon=True).start()

    def _health_loop(self, ep: Endpoint) -> None:
        deadline = time.time() + (45 * 60 if ep.kind == "runpod" else 20 * 60)
        headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
        while ep.id in self.endpoints and time.time() < deadline:
            if ep.kind == "local" and ep.job_id:
                job = self.jobs.jobs.get(ep.job_id)
                if job and job.status != "running" and ep.backend != "ollama":
                    ep.status, ep.detail = "error", f"server exited ({job.status}): {explain_failure(job.lines, ep.task)}"
                    return
                if job and any(FATAL_LOG.search(line) for line in job.lines[-60:]):
                    ep.status, ep.detail = "error", explain_failure(job.lines, ep.task)
                    return
                if job and ep.backend == "ollama" and job.status == "failed":
                    ep.status, ep.detail = "error", "ollama create failed - is the Ollama app running?"
                    return
            try:
                r = httpx.get(f"{ep.base_url}/models", headers=headers, timeout=5)
                if r.status_code == 200:
                    ids = [m.get("id") for m in r.json().get("data", []) if m.get("id")]
                    if ep.backend == "ollama" and ep.model not in ids and ep.model + ":latest" not in ids:
                        raise httpx.HTTPError("model not imported yet")
                    if ids and ep.backend != "ollama":
                        ep.model = ids[0]
                    if not self._smoke(ep, headers):
                        time.sleep(2)
                        continue
                    ep.status, ep.detail = "ready", ep.detail if ep.kind == "runpod" else ""
                    ep.ready_at = ep.ready_at or time.time()
                    if ep.kind != "local":
                        self._save()
                    return
            except _SmokeFailed:
                job = self.jobs.jobs.get(ep.job_id) if ep.job_id else None
                if job:
                    ep.detail = explain_failure(job.lines, ep.task) + f" · {ep.detail}"
                return
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(3 if ep.kind == "local" else 10)
        if ep.id in self.endpoints and ep.status != "ready":
            ep.status = "error"
            ep.detail = "did not become healthy in time"
