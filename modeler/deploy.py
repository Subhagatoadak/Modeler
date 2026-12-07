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

from . import runpod
from .config import app_dir
from .jobs import JobRunner
from .util import which

BACKENDS = {
    "mlx": {"label": "MLX server", "platforms": ["apple"]},
    "llamacpp": {"label": "llama.cpp server", "platforms": ["apple", "cuda", "cpu"]},
    "vllm": {"label": "vLLM", "platforms": ["cuda"]},
    "ollama": {"label": "Ollama", "platforms": ["apple", "cuda", "cpu"]},
}


@dataclass
class Endpoint:
    id: str
    name: str
    kind: str  # local | runpod | custom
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

    def public(self) -> dict:
        d = asdict(self)
        d["api_key"] = bool(self.api_key)
        return d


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
    p = Path(path).expanduser()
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


def local_command(backend: str, path: str, port: int, ctx: int, name: str) -> tuple[list[str], str, str]:
    """Returns (command, base_url, model_name)."""
    p = Path(path).expanduser()
    base = f"http://127.0.0.1:{port}/v1"
    if backend == "mlx":
        return (["uvx", "--python", "3.12", "--from", "mlx-lm", "mlx_lm.server", "--model", str(p),
                 "--host", "127.0.0.1", "--port", str(port)], base, str(p))
    if backend == "llamacpp":
        gguf = pick_gguf(p)
        if not gguf:
            raise ValueError("no .gguf file found - quantize to GGUF first")
        binary = which("llama-server") or "llama-server"
        return ([binary, "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-ngl", "999"],
                base, gguf.stem)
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


class EndpointRegistry:
    def __init__(self, jobs: JobRunner, path: Path | None = None):
        self.jobs = jobs
        self.path = path or app_dir() / "endpoints.json"
        self.endpoints: dict[str, Endpoint] = {}
        self._lock = threading.Lock()
        try:
            for d in json.loads(self.path.read_text()):
                ep = Endpoint(**d)
                if ep.kind != "local":
                    ep.status = "starting" if ep.kind == "runpod" else ep.status
                    self.endpoints[ep.id] = ep
        except (OSError, ValueError, TypeError):
            pass
        for ep in list(self.endpoints.values()):
            self._watch(ep)

    def _save(self) -> None:
        with self._lock:
            data = [asdict(e) for e in self.endpoints.values() if e.kind != "local"]
        self.path.write_text(json.dumps(data, indent=1))
        self.path.chmod(0o600)

    def list(self) -> list[dict]:
        return [e.public() for e in sorted(self.endpoints.values(), key=lambda e: e.created, reverse=True)]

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

    def launch_local(self, path: str, backend: str, system_kind: str, port: int | None = None, ctx: int = 8192) -> Endpoint:
        backend = backend if backend and backend != "auto" else detect_backend(path, system_kind)
        port = port or free_port()
        name = re.sub(r"[^a-z0-9._-]", "-", Path(path).stem.lower())[:40] or "model"
        cmd, base, model = local_command(backend, path, port, ctx, name)
        ep = Endpoint(id=uuid.uuid4().hex[:10], name=name, kind="local", base_url=base, model=model, backend=backend)
        job = self.jobs.start("serve", f"Serve {name} ({BACKENDS[backend]['label']})", cmd,
                              cwd=str(Path(path).expanduser().parent), meta={"endpoint": ep.id})
        ep.job_id = job.id
        self.endpoints[ep.id] = ep
        self._watch(ep)
        return ep

    def launch_runpod(self, api_key: str, *, model: str, gpu_type_id: str, gpu_count: int, max_model_len: int,
                      hf_token: str, cloud_type: str, quantization: str | None, price_hr: float | None,
                      volume_gb: int = 100) -> Endpoint:
        key = secrets.token_urlsafe(24)
        name = "modeler-" + re.sub(r"[^a-z0-9-]", "-", model.split("/")[-1].lower())[:30]
        pod = runpod.create_vllm_pod(
            api_key, name=name, model=model, gpu_type_id=gpu_type_id, gpu_count=gpu_count,
            max_model_len=max_model_len, vllm_api_key=key, hf_token=hf_token, cloud_type=cloud_type,
            quantization=quantization, volume_gb=volume_gb,
        )
        pod_id = pod.get("id")
        if not pod_id:
            raise runpod.RunPodError(f"unexpected response: {str(pod)[:300]}")
        ep = Endpoint(id=uuid.uuid4().hex[:10], name=name, kind="runpod", base_url=runpod.proxy_url(pod_id),
                      model=model, api_key=key, backend="vllm", pod_id=pod_id, price_hr=price_hr,
                      detail=f"{gpu_count}x {gpu_type_id} · booting (image pull + model download can take 5-20 min)")
        self.endpoints[ep.id] = ep
        self._save()
        self._watch(ep)
        return ep

    def stop(self, ep_id: str, runpod_key: str = "") -> None:
        ep = self.get(ep_id)
        if ep.kind == "local" and ep.job_id:
            try:
                self.jobs.cancel(ep.job_id)
            except KeyError:
                pass
        if ep.kind == "runpod" and ep.pod_id:
            runpod.terminate_pod(runpod_key, ep.pod_id)
        ep.status = "stopped"
        self.endpoints.pop(ep_id, None)
        self._save()

    # ------------------------------------------------------------------ health
    def _watch(self, ep: Endpoint) -> None:
        threading.Thread(target=self._health_loop, args=(ep,), daemon=True).start()

    def _health_loop(self, ep: Endpoint) -> None:
        deadline = time.time() + (45 * 60 if ep.kind == "runpod" else 20 * 60)
        headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
        while ep.id in self.endpoints and time.time() < deadline:
            if ep.kind == "local" and ep.job_id:
                job = self.jobs.jobs.get(ep.job_id)
                if job and job.status != "running" and ep.backend != "ollama":
                    ep.status, ep.detail = "error", f"server exited ({job.status}) - see logs"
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
                    ep.status, ep.detail = "ready", ep.detail if ep.kind == "runpod" else ""
                    if ep.kind != "local":
                        self._save()
                    return
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(3 if ep.kind == "local" else 10)
        if ep.id in self.endpoints and ep.status != "ready":
            ep.status = "error"
            ep.detail = "did not become healthy in time"
