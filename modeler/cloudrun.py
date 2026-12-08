"""Run GPU-only jobs (GPTQ/AWQ/FP8/bnb quantization, distillation) on a RunPod pod.

Flow:
  1. The job's scripts are packed into a small tar.gz, base64-encoded into the pod's env (MODELER_BUNDLE).
  2. The pod boots a stock PyTorch image, unpacks the bundle, starts a tiny token-protected HTTP server
     (serve.py, port 8000 behind RunPod's HTTPS proxy) and runs the job with uv.
  3. Modeler polls /status and /log (streamed into the job console). When the job succeeds it reads
     /manifest and downloads the result folder with the normal download manager (resumable, sha256-checked).
  4. When the download completes the pod is terminated. A failed or cancelled job terminates it right away;
     a failed *download* keeps the pod so you can retry - the job's max-hours limit still applies.
"""

from __future__ import annotations

import base64
import json
import io
import math
import re
import secrets
import tarfile
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import httpx

from . import distill, quantize, runpod, synth, training
from .deploy import Endpoint, EndpointRegistry
from .downloader import DownloadManager, FileItem
from .jobs import Job, JobRunner

JOB_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
WORK = "/workspace/job"
POLL = 5.0
# NVIDIA-only quantization methods (mlx / gguf run on the Mac itself)
GPU_METHODS = tuple(m for m, v in quantize.METHODS.items() if v["platforms"] == ["cuda"])

SERVE_PY = r'''
"""Modeler job server: status, log and result files of this pod's job, behind a secret token."""
import hashlib, json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).parent
TOKEN = os.environ["MODELER_TOKEN"]
RESULT = Path(os.environ["MODELER_RESULT"])


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        parts = u.path.strip("/").split("/", 2)
        if len(parts) < 2 or parts[0] != TOKEN:
            return self.send_json({"error": "not found"}, 404)
        route = parts[1]
        if route == "status":
            ec = ROOT / "exit_code"
            log = ROOT / "out" / "job.log"
            code = int(ec.read_text().strip() or 1) if ec.exists() else None
            return self.send_json({"state": "running" if code is None else "done", "exit_code": code,
                                   "log_size": log.stat().st_size if log.exists() else 0})
        if route == "log":
            since = int(parse_qs(u.query).get("since", ["0"])[0])
            log = ROOT / "out" / "job.log"
            data = b""
            if log.exists():
                with open(log, "rb") as f:
                    f.seek(since)
                    data = f.read(256 * 1024)
            return self.send_json({"text": data.decode("utf-8", "replace"), "next": since + len(data)})
        if route == "manifest":
            m = ROOT / "manifest.json"
            return self.send_json(json.loads(m.read_text()) if m.exists() else {"error": "no result yet"},
                                  200 if m.exists() else 404)
        if route == "files" and len(parts) == 3:
            p = (RESULT / unquote(parts[2])).resolve()
            if RESULT.resolve() not in p.parents or not p.is_file():
                return self.send_json({"error": "not found"}, 404)
            size = p.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                start = int(a or 0)
                end = min(int(b), size - 1) if b else size - 1
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            with open(p, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            return
        self.send_json({"error": "not found"}, 404)

    def do_PUT(self):
        """Uploads from Modeler (e.g. local datasets): PUT /<token>/upload/<path>?offset=N, then PUT /<token>/uploads-done."""
        u = urlparse(self.path)
        parts = u.path.strip("/").split("/", 2)
        if len(parts) < 2 or parts[0] != TOKEN:
            return self.send_json({"error": "not found"}, 404)
        if parts[1] == "uploads-done":
            (ROOT / "uploads.done").write_text("ok")
            return self.send_json({"ok": True})
        if parts[1] != "upload" or len(parts) < 3:
            return self.send_json({"error": "not found"}, 404)
        base = (ROOT / "uploads").resolve()
        p = (base / unquote(parts[2])).resolve()
        if base not in p.parents:
            return self.send_json({"error": "bad path"}, 400)
        p.parent.mkdir(parents=True, exist_ok=True)
        offset = int(parse_qs(u.query).get("offset", ["0"])[0])
        n = int(self.headers.get("Content-Length") or 0)
        with open(p, "r+b" if offset and p.exists() else "wb") as f:
            f.seek(offset)
            left = n
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
            f.truncate(offset + n)
        return self.send_json({"ok": True, "size": p.stat().st_size})


def manifest():
    files = []
    if RESULT.is_dir():
        for p in sorted(RESULT.rglob("*")):
            if p.is_file() and not any(x.startswith("checkpoint") for x in p.relative_to(RESULT).parts):
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                files.append({"path": str(p.relative_to(RESULT)), "size": p.stat().st_size, "sha256": h.hexdigest()})
    (ROOT / "manifest.json").write_text(json.dumps({"result": RESULT.name, "files": files}))


if __name__ == "__main__":
    if sys.argv[1:] == ["manifest"]:
        manifest()
    else:
        ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("MODELER_PORT", "8000"))), H).serve_forever()
'''

# The pod's start command. `exit_code` makes a container restart serve the finished result instead of re-running.
BOOTSTRAP = r'''set -u
mkdir -p {work} && cd {work}
if [ ! -f run.sh ]; then echo "$MODELER_BUNDLE" | base64 -d | tar -xz; fi
python3 serve.py &
if [ ! -f exit_code ]; then
  mkdir -p out && cd out
  {{
    echo "▶ pod $(hostname) · $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | paste -sd ';' -)"
    command -v uv >/dev/null || {{ curl -LsSf https://astral.sh/uv/install.sh | sh; }}
    export PATH="$HOME/.local/bin:$PATH"
    if [ -f ../uploads.expected ]; then
      echo "  waiting for Modeler to upload the job's files…"
      while [ ! -f ../uploads.done ]; do sleep 2; done
      echo "  ✔ files received"
    fi
    bash ../run.sh
  }} >> job.log 2>&1
  code=$?
  cd {work}
  if [ "$code" = 0 ]; then python3 serve.py manifest >> out/job.log 2>&1 || code=1; fi
  echo "$code" > exit_code
fi
wait
'''.format(work=WORK)


class CloudRunError(ValueError):
    pass


def bundle(files: dict[str, str]) -> str:
    """tar.gz + base64 of {relative path: text}."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o755 if name.endswith(".sh") else 0o644, int(time.time())
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def is_repo_id(s: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", s or ""))


# ------------------------------------------------------------------ job specs
def quantize_spec(method: str, repo: str, options: dict | None = None) -> dict:
    """Pod files for quantizing a Hugging Face repo with a GPU method."""
    if method not in GPU_METHODS:
        raise CloudRunError(f"{method} runs on this machine - RunPod is for the NVIDIA-only methods (gptq, awq, fp8, bnb)")
    if not is_repo_id(repo):
        raise CloudRunError("enter the model's Hugging Face repo id (org/name) - the pod downloads it from the Hub")
    plan = quantize.build_plan(method, repo, f"{WORK}/out", options or {}, "cuda", require_source=False)
    files = {f"out/{k}": v for k, v in plan.files.items()}
    files["run.sh"] = f"set -euo pipefail\nbash {WORK}/out/quantize_{method}.sh\n"
    return {"files": files, "result": plan.output, "title": f"Quantize {repo} → {method} (RunPod)",
            "name": f"{repo.split('/')[-1]}-{method}"}


def distill_spec(pipeline: dict) -> dict:
    """Pod files for a distillation pipeline. Everything it needs must come from the Hub."""
    errors, _, cfg = distill.validate(pipeline)
    if errors:
        raise CloudRunError("; ".join(errors))
    problems = []
    if "quantize" in cfg:
        problems.append("remove the quantize node (gguf/mlx run on your Mac - quantize the downloaded student afterwards)")
    if (cfg.get("dataset") or {}).get("local_path"):
        problems.append("the dataset uses a local file - use a Hugging Face dataset name for RunPod runs")
    t = cfg.get("teacher") or {}
    if t and t.get("source") == "endpoint" and re.search(r"//(localhost|127\.|0\.0\.0\.0|\[::1\])", t.get("endpoint_url", "")):
        problems.append("the teacher endpoint is on this machine - the pod cannot reach it")
    for role in ("teacher", "student"):
        m = (cfg.get(role) or {}).get("model", "")
        if m and not (role == "teacher" and t.get("source") == "endpoint") and not is_repo_id(m):
            problems.append(f"the {role} model {m!r} is a local path - use a Hugging Face repo id")
    if problems:
        raise CloudRunError("; ".join(problems))
    result = distill.compile_pipeline(pipeline, f"{WORK}/out", "cuda")
    files = {f"out/{k}": v for k, v in result["files"].items()}
    files["run.sh"] = f"set -euo pipefail\nbash {WORK}/out/run_pipeline.sh\n"
    out_dir = cfg.get("export", {}).get("output_dir") or "distilled-student"
    result_dir = out_dir if out_dir.startswith("/") else f"{WORK}/out/{out_dir}"
    student = (cfg.get("student") or {}).get("model", "student").split("/")[-1]
    return {"files": files, "result": result_dir, "title": f"Distill → {student} (RunPod)", "name": f"{student}-distilled"}


def train_spec(kind: str, cfg: dict, root: Path) -> dict:
    """Pod files for fine-tuning (kind="finetune") or a neural-network head (kind="head")."""
    base = str(cfg.get("base") or "")
    if not is_repo_id(base):
        raise CloudRunError("for RunPod runs choose the base model by Hugging Face repo id (org/name) - the pod downloads it")
    if kind == "finetune" and cfg.get("engine") == "mlx":
        raise CloudRunError("MLX runs on your Mac - switch the engine to PyTorch for RunPod")
    name = re.sub(r"[^\w.-]+", "-", str(cfg.get("name") or base.split("/")[-1] + ("-ft" if kind == "finetune" else "-head")))
    out_dir = f"{WORK}/out/{name}"
    result = (training.compile_finetune(cfg, out_dir, "cuda", root, work=WORK) if kind == "finetune"
              else training.compile_head(cfg, out_dir, root, work=WORK))
    if not result["ok"]:
        raise CloudRunError("; ".join(result["errors"]))
    script = "run_train.sh" if kind == "finetune" else "run_head.sh"
    files = {f"out/{name}/{k}": v for k, v in result["files"].items()}  # the scripts run from their own folder
    files["run.sh"] = (f"set -euo pipefail\nbash {out_dir}/{script}\n"
                       f"mkdir -p {WORK}/result && mv {out_dir}/model {WORK}/result/{name}\n")
    title = (f"Fine-tune {base.split('/')[-1]} (RunPod)" if kind == "finetune" else f"Train head on {base.split('/')[-1]} (RunPod)")
    return {"files": files, "result": f"{WORK}/result/{name}", "title": title, "name": name, "uploads": result["uploads"]}


def estimate(kind: str, params_b: float, method: str = "", teacher_b: float = 0.0) -> dict:
    """Rough VRAM need (GB) and runtime (hours) for picking a GPU. Distill: params_b is the student."""
    p = max(float(params_b or 1), 0.1)
    if kind == "quantize":
        vram = p * 2 * 1.3 + 6  # bf16 weights + calibration activations + CUDA context headroom
        hours = {"fp8": 0.1, "bnb": 0.1}.get(method, 0.25) + p * ({"fp8": 0.01, "bnb": 0.01}.get(method, 0.06))
        disk = p * 2 * 2 + 20
    elif kind == "head":
        vram = p * 4 * (1.2 if method == "frozen" else 4) + 6
        hours, disk = 0.3 + p * 0.3, p * 4 * 2 + 30
    elif kind == "generate":
        vram, hours, disk = p * 2 * 1.3 + 10, 0.5 + p * 0.1, p * 2 * 2 + 40
    elif method == "qlora":
        vram = p * 0.6 + 10  # 4-bit base + adapters + activations
        hours = 1.0 + p * 0.6
        disk = p * 2 * 3 + 40
    elif method == "lora":
        vram = p * 2 * 1.5 + 8  # frozen bf16 student + small adapters/optimizer + activations
        hours = 1.0 + p * 0.5
        disk = p * 2 * 3 + 40
    else:
        vram = p * 2 * 4 + 8  # full fine-tune: weights + grads + AdamW states + activations
        hours = 1.0 + p * 0.5
        disk = p * 2 * 3 + 40
    if kind != "quantize" and teacher_b:
        vram += teacher_b * 2 * 1.1  # bf16 teacher for logits / synthetic answers
        hours += teacher_b * 0.15
        disk += teacher_b * 2
    return {"vram_gb": math.ceil(vram), "hours": round(hours, 2), "volume_gb": int(min(max(disk, 50), 1000))}


# ------------------------------------------------------------------ runner
class CloudRunner:
    def __init__(self, registry: EndpointRegistry, jobs: JobRunner, downloads: DownloadManager, settings):
        self.registry, self.jobs, self.downloads, self.settings = registry, jobs, downloads, settings
        self._threads: dict[str, threading.Thread] = {}

    def _key(self) -> str:
        return self.settings.get("runpod_api_key")

    def launch(self, spec: dict, *, gpu_type_id: str, gpu_count: int = 1, cloud_type: str = "SECURE",
               max_hours: float = 4.0, price_hr: float | None = None, dest: str, volume_gb: int = 100) -> Job:
        budget = float(self.settings.get("monthly_budget") or 0)
        self.registry.check_budget(budget, price_hr or 0)
        if max_hours <= 0:
            raise CloudRunError("max hours must be above 0 - it is the safety limit that stops a stuck pod")
        token = secrets.token_urlsafe(24)
        uploads = {k: str(v) for k, v in (spec.get("uploads") or {}).items()}
        for rel, local in uploads.items():
            if not Path(local).is_file():
                raise CloudRunError(f"file to upload not found: {local}")
        extra = {"uploads.expected": json.dumps(sorted(uploads))} if uploads else {}
        env = {"MODELER_TOKEN": token, "MODELER_RESULT": spec["result"], "MODELER_BUNDLE": bundle(
            {"serve.py": SERVE_PY.lstrip(), **spec["files"], **extra}), "HF_HOME": "/workspace/hf", "PYTHONUNBUFFERED": "1"}
        if len(env["MODELER_BUNDLE"]) > 120_000:
            raise CloudRunError("the job's files are too large to send at pod start - keep generated scripts small")
        if self.settings.get("hf_token"):
            env["HF_TOKEN"] = self.settings.get("hf_token")
        name = "modeler-job-" + re.sub(r"[^a-z0-9-]", "-", spec["name"].lower())[:30]
        pod = runpod.create_pod(self._key(), name=name, image=JOB_IMAGE, gpu_type_id=gpu_type_id, gpu_count=gpu_count,
                                env=env, entrypoint=["bash", "-c"], start_cmd=[BOOTSTRAP], cloud_type=cloud_type,
                                volume_gb=volume_gb, container_disk_gb=40, ports=["8000/http"])
        pod_id = pod.get("id")
        if not pod_id:
            raise runpod.RunPodError(f"unexpected response: {str(pod)[:300]}")
        dest_dir = str(Path(dest).expanduser() / Path(spec["result"]).name)
        ep = Endpoint(id=uuid.uuid4().hex[:10], name=name, kind="job", base_url=runpod.proxy_root(pod_id), pod_id=pod_id,
                      price_hr=price_hr, detail=f"{gpu_count}x {gpu_type_id} · {spec['title']}",
                      launch={"token": token, "title": spec["title"], "dest": dest_dir, "max_hours": max_hours,
                              "result": spec["result"], "log_offset": 0, "download_id": None,
                              "uploads": uploads, "uploaded": not uploads})
        self.registry.add_job_pod(ep)
        job = self._job(ep)
        self.jobs.log(job, f"▶ RunPod pod {pod_id} · {gpu_count}x {gpu_type_id} · {cloud_type.lower()} cloud"
                           + (f" · ${price_hr:.2f}/hr" if price_hr else "") + f" · stops after {max_hours:g} h at most")
        self.jobs.log(job, "  waiting for the pod to boot (image pull usually takes 2-6 min)…")
        self._spawn(ep, job)
        return job

    def _job(self, ep: Endpoint) -> Job:
        job = self.jobs.start_remote("cloudrun", ep.launch["title"],
                                     meta={"endpoint": ep.id, "pod_id": ep.pod_id, "output": ep.launch["dest"],
                                           "price_hr": ep.price_hr},
                                     on_cancel=lambda j: self._cancel(ep.id, j))
        ep.job_id = job.id
        return job

    def resume(self) -> None:
        """Re-attach to job pods that were running when the app quit."""
        for ep in self.registry.job_pods():
            job = self._job(ep)
            self.jobs.log(job, f"↻ re-attached to RunPod pod {ep.pod_id}")
            self._spawn(ep, job)

    def _spawn(self, ep: Endpoint, job: Job) -> None:
        t = threading.Thread(target=self._watch, args=(ep, job), daemon=True)
        self._threads[ep.id] = t
        t.start()

    def _cancel(self, ep_id: str, job: Job) -> None:
        self._terminate(ep_id, job, "cancelled")
        self.jobs.finish(job, "cancelled")

    def _terminate(self, ep_id: str, job: Job, why: str) -> None:
        if ep_id not in self.registry.endpoints:
            return
        try:
            self.registry.stop(ep_id, self._key(), reason=why)
            self.jobs.log(job, f"■ pod terminated ({why})")
        except Exception as exc:  # noqa: BLE001 - surface, never crash the watcher
            self.jobs.log(job, f"⚠ could not terminate the pod - stop it at runpod.io/console/pods: {exc}")

    def _alive(self, ep: Endpoint, job: Job) -> bool:
        if job.status != "running":
            return False
        if ep.id not in self.registry.endpoints:  # stopped by the budget guard, max-hours or the user
            self.jobs.log(job, "■ the pod was stopped (budget, time limit or manually)")
            self.jobs.finish(job, "failed")
            return False
        return True

    def _watch(self, ep: Endpoint, job: Job) -> None:
        root = f"{ep.base_url}/{ep.launch['token']}"
        client = httpx.Client(timeout=30, follow_redirects=True)
        booted = False
        try:
            while self._alive(ep, job):
                try:
                    st = client.get(f"{root}/status")
                    st.raise_for_status()
                    status = st.json()
                except (httpx.HTTPError, ValueError):
                    time.sleep(POLL)  # pod still booting (proxy answers 404/502 until port 8000 is up)
                    continue
                if not booted:
                    booted, ep.status = True, "ready"
                    ep.ready_at = ep.ready_at or time.time()
                    self.jobs.log(job, "✔ pod is up - job output follows")
                if not ep.launch.get("uploaded", True) and status.get("state") == "running":
                    if not self._upload(client, root, ep, job):
                        time.sleep(POLL)
                        continue
                self._pull_log(client, root, ep, job)
                if status.get("state") == "done":
                    self._pull_log(client, root, ep, job)
                    if status.get("exit_code") == 0:
                        self._download(client, root, ep, job)
                    else:
                        self.jobs.log(job, f"✖ job failed on the pod (exit code {status.get('exit_code')})")
                        self._terminate(ep.id, job, "job failed")
                        self.jobs.finish(job, "failed", status.get("exit_code"))
                    return
                time.sleep(POLL)
        finally:
            client.close()

    UPLOAD_CHUNK = 8 << 20

    def _upload(self, client: httpx.Client, root: str, ep: Endpoint, job: Job) -> bool:
        """Send local files (datasets) to the pod in resumable chunks. True when all are there."""
        done = ep.launch.setdefault("upload_offsets", {})
        for rel, local in (ep.launch.get("uploads") or {}).items():
            size = Path(local).stat().st_size
            off = int(done.get(rel, 0))
            if off == 0:
                self.jobs.log(job, f"⬆ uploading {Path(local).name} ({size / 1e6:.1f} MB)")
            with open(local, "rb") as f:
                while off < size or (size == 0 and rel not in done):
                    f.seek(off)
                    chunk = f.read(self.UPLOAD_CHUNK)
                    try:
                        r = client.put(f"{root}/upload/{quote(rel)}", params={"offset": off}, content=chunk, timeout=300)
                        r.raise_for_status()
                    except httpx.HTTPError as exc:
                        self.jobs.log(job, f"  upload interrupted ({exc}) - retrying")
                        return False
                    off += len(chunk)
                    done[rel] = off
                    self.registry._save()
                    if size == 0:
                        break
        try:
            client.put(f"{root}/uploads-done", content=b"", timeout=60).raise_for_status()
        except httpx.HTTPError:
            return False
        ep.launch["uploaded"] = True
        self.registry._save()
        self.jobs.log(job, "✔ upload finished - the job starts now")
        return True

    def _pull_log(self, client: httpx.Client, root: str, ep: Endpoint, job: Job) -> None:
        while True:
            try:
                r = client.get(f"{root}/log", params={"since": ep.launch.get("log_offset", 0)})
                d = r.json()
            except (httpx.HTTPError, ValueError):
                return
            if d.get("text"):
                text = d["text"].replace("\r", "\n")
                self.jobs.log(job, text.rstrip("\n"))
            if d.get("next", 0) == ep.launch.get("log_offset", 0):
                return
            ep.launch["log_offset"] = d["next"]
            self.registry._save()
            if len(d.get("text", "")) < 256 * 1024:
                return

    def _download(self, client: httpx.Client, root: str, ep: Endpoint, job: Job) -> None:
        dl_id = ep.launch.get("download_id")
        if not dl_id:
            try:
                m = client.get(f"{root}/manifest").json()
            except (httpx.HTTPError, ValueError) as exc:
                self.jobs.log(job, f"✖ could not read the result list: {exc}")
                self.jobs.finish(job, "failed")
                return
            files = [FileItem(url=f"{root}/files/" + quote(f["path"], safe="/"), rel_path=f["path"], size=f["size"],
                              sha256=f["sha256"]) for f in m.get("files", [])]
            if not files:
                self.jobs.log(job, "✖ the job finished but wrote no files")
                self._terminate(ep.id, job, "no output")
                self.jobs.finish(job, "failed")
                return
            total = sum(f.size or 0 for f in files)
            self.jobs.log(job, f"⬇ downloading {len(files)} files ({total / 1e9:.2f} GB) to {ep.launch['dest']}")
            try:
                dl = self.downloads.add(Path(ep.launch["dest"]).name, ep.launch["dest"], files, source="url")
            except ValueError as exc:  # e.g. not enough disk space: keep the pod so nothing is lost
                self.jobs.log(job, f"✖ {exc} - the pod is kept until its time limit so you can free space and retry")
                self.jobs.finish(job, "failed")
                return
            dl_id = ep.launch["download_id"] = dl.id
            self.registry._save()
        last = -1.0
        while self._alive(ep, job):
            try:
                d = self.downloads.get(dl_id).to_dict()
            except KeyError:
                self.jobs.log(job, "✖ the download was removed - the pod is kept until its time limit")
                self.jobs.finish(job, "failed")
                return
            if d["status"] == "completed":
                self.jobs.log(job, f"✔ result saved to {ep.launch['dest']}")
                self._terminate(ep.id, job, "job finished")
                self.jobs.finish(job, "succeeded", 0)
                return
            if d["status"] in ("error", "cancelled"):
                self.jobs.log(job, f"✖ download {d['status']}: {d.get('error') or ''} - resume it on the Downloads page; "
                                   "the pod is kept until its time limit")
                self.jobs.finish(job, "failed")
                return
            pct = 100 * d["downloaded"] / d["total"] if d.get("total") else 0
            if pct - last >= 10:
                self.jobs.log(job, f"  download {pct:.0f}%")
                last = pct
            time.sleep(1.0)
