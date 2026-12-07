"""Resumable download manager.

* Every file is streamed into ``<name>.part`` and resumed with HTTP Range requests.
* Network failures never fail a job: it switches to ``waiting_network`` and retries with
  back-off until the connection is back (or the user pauses/cancels).
* Job state is persisted, so downloads continue after the app restarts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse

import httpx

from .config import Settings, app_dir
from .util import safe_join

CHUNK = 1 << 20
USER_AGENT = "Modeler/0.1 (+desktop model downloader)"
RUNNING_STATES = {"downloading", "waiting_network", "verifying"}


class RetryableError(Exception):
    pass


class FatalDownloadError(Exception):
    pass


@dataclass
class FileItem:
    url: str
    rel_path: str
    size: int | None = None
    sha256: str | None = None
    downloaded: int = 0
    status: str = "pending"  # pending, downloading, verifying, done, error
    error: str | None = None
    auto_name: bool = False  # name may be replaced by Content-Disposition


@dataclass
class DownloadJob:
    id: str
    name: str
    source: str  # "hf" | "url"
    dest_dir: str
    files: list[FileItem]
    status: str = "queued"  # queued, downloading, waiting_network, verifying, paused, completed, error, cancelled
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    use_hf_auth: bool = False
    repo: str | None = None
    # runtime only
    speed: float = 0.0
    retry_at: float | None = None

    def to_dict(self, runtime: bool = True) -> dict:
        d = asdict(self)
        if not runtime:
            d.pop("speed")
            d.pop("retry_at")
            return d
        sizes = [f.size for f in self.files]
        d["total"] = sum(s or 0 for s in sizes)
        d["total_known"] = all(s is not None for s in sizes)
        d["downloaded"] = sum(f.downloaded for f in self.files)
        d["files_done"] = sum(f.status == "done" for f in self.files)
        remaining = d["total"] - d["downloaded"]
        d["eta"] = (remaining / self.speed) if self.speed > 0 and d["total_known"] else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DownloadJob":
        files = [FileItem(**f) for f in d.pop("files", [])]
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(files=files, **known)


_ONLINE_CACHE: dict[str, tuple[float, bool]] = {}


def is_online(host: str = "huggingface.co", port: int = 443, timeout: float = 2.5) -> bool:
    now = time.time()
    cached = _ONLINE_CACHE.get(host)
    if cached and now - cached[0] < 5:
        return cached[1]
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        ok = True
    except OSError:
        ok = False
    _ONLINE_CACHE[host] = (now, ok)
    return ok


def filename_from_url(url: str) -> str:
    name = unquote(Path(urlparse(url).path).name)
    name = re.sub(r"[^\w.\-+ ()\[\]]", "_", name).strip(" .")
    return name or "download.bin"


def _filename_from_disposition(value: str | None) -> str | None:
    if not value:
        return None
    m = re.search(r"filename\*=(?:UTF-8'')?([^;]+)", value, re.I) or re.search(
        r'filename="?([^";]+)"?', value, re.I
    )
    if not m:
        return None
    name = Path(unquote(m.group(1).strip().strip('"'))).name
    name = re.sub(r"[^\w.\-+ ()\[\]]", "_", name).strip(" .")
    return name or None


def _describe_status(code: int) -> str:
    return {
        401: "HTTP 401 - authentication required (add a Hugging Face token in Settings)",
        403: "HTTP 403 - access denied (gated model? accept its license on huggingface.co)",
        404: "HTTP 404 - file not found",
    }.get(code, f"HTTP {code}")


class DownloadManager:
    def __init__(
        self,
        settings: Settings,
        state_path: Path | None = None,
        client_factory: Callable[[], httpx.Client] | None = None,
        retry_cap: float = 30.0,
    ):
        self.settings = settings
        self.state_path = state_path or app_dir() / "downloads.json"
        self.jobs: dict[str, DownloadJob] = {}
        self.retry_cap = retry_cap
        self._client_factory = client_factory or self._default_client
        self._lock = threading.RLock()
        self._threads: dict[str, threading.Thread] = {}
        self._stops: dict[str, threading.Event] = {}
        self._intent: dict[str, str] = {}
        self._run_locks: dict[str, threading.Lock] = {}
        self._samples: dict[str, deque] = {}
        self._session_bytes: dict[str, int] = {}
        self._last_save = 0.0
        self._load()

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _default_client() -> httpx.Client:
        return httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(30.0, read=60.0),
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
        )

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            return
        for d in raw.get("jobs", []):
            try:
                job = DownloadJob.from_dict(d)
            except TypeError:
                continue
            if job.status in RUNNING_STATES:
                job.status = "queued"  # interrupted by app exit -> resume automatically
            self.jobs[job.id] = job

    def save(self, force: bool = True) -> None:
        now = time.time()
        if not force and now - self._last_save < 2.0:
            return
        with self._lock:
            self._last_save = now
            data = {"jobs": [j.to_dict(runtime=False) for j in self.jobs.values()]}
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1))
            os.replace(tmp, self.state_path)

    def start(self) -> None:
        self.schedule()

    def shutdown(self) -> None:
        with self._lock:
            for job_id, t in list(self._threads.items()):
                if t.is_alive():
                    self._intent[job_id] = "shutdown"
                    self._stops[job_id].set()
        for t in list(self._threads.values()):
            t.join(timeout=3)
        self.save()

    # ------------------------------------------------------------------ public API
    def list(self) -> list[dict]:
        with self._lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)
            return [j.to_dict() for j in jobs]

    def get(self, job_id: str) -> DownloadJob:
        job = self.jobs.get(job_id)
        if not job:
            raise KeyError(job_id)
        return job

    def add(
        self,
        name: str,
        dest_dir: str,
        files: list[FileItem],
        source: str = "url",
        use_hf_auth: bool = False,
        repo: str | None = None,
    ) -> DownloadJob:
        if not files:
            raise ValueError("nothing to download")
        dest = Path(dest_dir).expanduser()
        dest.mkdir(parents=True, exist_ok=True)
        seen = set()
        for f in files:
            safe_join(dest, f.rel_path)  # validates
            if f.rel_path in seen:
                raise ValueError(f"duplicate file name {f.rel_path}")
            seen.add(f.rel_path)
        job = DownloadJob(
            id=uuid.uuid4().hex[:12],
            name=name,
            source=source,
            dest_dir=str(dest),
            files=files,
            use_hf_auth=use_hf_auth,
            repo=repo,
        )
        if repo:
            meta = dest / ".modeler.json"
            try:
                meta.write_text(json.dumps({"repo": repo, "source": source}))
            except OSError:
                pass
        with self._lock:
            self.jobs[job.id] = job
        self.save()
        self.schedule()
        return job

    def pause(self, job_id: str) -> None:
        with self._lock:
            job = self.get(job_id)
            t = self._threads.get(job_id)
            if t and t.is_alive():
                self._intent[job_id] = "pause"
                self._stops[job_id].set()
            if job.status in RUNNING_STATES | {"queued"}:
                job.status = "paused"
                job.speed = 0
        self.save()
        self.schedule()

    def resume(self, job_id: str) -> None:
        with self._lock:
            job = self.get(job_id)
            if job.status in ("completed",) or job.status in RUNNING_STATES:
                return
            for f in job.files:
                if f.status == "error":
                    f.status, f.error = "pending", None
            job.error = None
            job.status = "queued"
        self.save()
        self.schedule()

    def cancel(self, job_id: str) -> None:
        with self._lock:
            job = self.get(job_id)
            t = self._threads.get(job_id)
            if t and t.is_alive():
                self._intent[job_id] = "cancel"
                self._stops[job_id].set()
            else:
                self._remove_parts(job)
            if job.status != "completed":
                job.status = "cancelled"
                job.speed = 0
        self.save()

    def remove(self, job_id: str, delete_files: bool = False) -> None:
        with self._lock:
            job = self.get(job_id)
            t = self._threads.get(job_id)
            if t and t.is_alive():
                self._intent[job_id] = "cancel"
                self._stops[job_id].set()
        if t and t.is_alive():
            t.join(timeout=10)
        with self._lock:
            self._remove_parts(job)
            if delete_files:
                for f in job.files:
                    try:
                        safe_join(Path(job.dest_dir), f.rel_path).unlink(missing_ok=True)
                    except (OSError, ValueError):
                        pass
            self.jobs.pop(job_id, None)
        self.save()

    # ------------------------------------------------------------------ scheduling
    def schedule(self) -> None:
        with self._lock:
            limit = max(1, int(self.settings.get("max_concurrent_downloads", 2) or 2))
            running = sum(1 for t in self._threads.values() if t.is_alive())
            queued = sorted((j for j in self.jobs.values() if j.status == "queued"), key=lambda j: j.created)
            for job in queued:
                if running >= limit:
                    break
                existing = self._threads.get(job.id)
                stop = threading.Event()
                self._stops[job.id] = stop
                self._intent.pop(job.id, None)
                job.status = "downloading"
                t = threading.Thread(target=self._run, args=(job, stop, existing), daemon=True, name=f"dl-{job.id}")
                self._threads[job.id] = t
                t.start()
                running += 1

    def _current(self, job: DownloadJob, stop: threading.Event) -> bool:
        return self._stops.get(job.id) is stop

    def _run(self, job: DownloadJob, stop: threading.Event, previous: threading.Thread | None) -> None:
        if previous is not None and previous.is_alive():
            previous.join()
        lock = self._run_locks.setdefault(job.id, threading.Lock())
        with lock:
            try:
                for f in job.files:
                    if f.status == "done":
                        continue
                    self._download_file(job, f, stop)
                    if stop.is_set():
                        break
                with self._lock:
                    if not self._current(job, stop):
                        return
                    if stop.is_set():
                        intent = self._intent.pop(job.id, "pause")
                        if intent == "cancel":
                            self._remove_parts(job)
                            if job.status != "completed":
                                job.status = "cancelled"
                        elif intent == "shutdown":
                            job.status = "queued"
                        else:
                            job.status = "paused"
                    elif any(f.status == "error" for f in job.files):
                        job.status = "error"
                    else:
                        job.status = "completed"
                        job.finished = time.time()
                        job.error = None
            except Exception as exc:  # unexpected - surface it, don't crash the thread silently
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
            finally:
                job.speed = 0
                job.retry_at = None
                self.save()
        if self._intent.get(job.id) != "shutdown":
            self.schedule()

    # ------------------------------------------------------------------ per file
    def _download_file(self, job: DownloadJob, f: FileItem, stop: threading.Event) -> None:
        attempt = 0
        while not stop.is_set():
            before = f.downloaded
            try:
                self._fetch(job, f, stop)
                return
            except FatalDownloadError as exc:
                f.status, f.error = "error", str(exc)
                job.error = f"{f.rel_path}: {exc}"
                return
            except (httpx.TransportError, RetryableError) as exc:
                if stop.is_set():
                    return
                if f.downloaded > before:
                    attempt = 0
                delay = min(self.retry_cap, 2 ** attempt)
                attempt += 1
                job.status = "waiting_network"
                job.error = f"{type(exc).__name__}: {exc}".strip()[:300]
                job.speed = 0
                job.retry_at = time.time() + delay
                self.save(force=False)
                stop.wait(delay)
                job.retry_at = None
            except OSError as exc:
                f.status, f.error = "error", f"disk error: {exc}"
                job.error = f"{f.rel_path}: disk error: {exc}"
                return

    def _fetch(self, job: DownloadJob, f: FileItem, stop: threading.Event) -> None:
        dest = Path(job.dest_dir)
        final = safe_join(dest, f.rel_path)
        part = final.with_name(final.name + ".part")

        if final.exists() and not part.exists() and (f.size is None or final.stat().st_size == f.size):
            f.size = final.stat().st_size
            f.downloaded = f.size
            f.status = "done"
            return

        offset = part.stat().st_size if part.exists() else 0
        if f.size is not None and offset > f.size:
            part.unlink()
            offset = 0
        f.downloaded = offset
        if f.size is not None and f.size > 0 and offset == f.size:
            self._finalize(job, f, part, final, stop)
            return

        headers = {}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        token = self.settings.get("hf_token")
        if job.use_hf_auth and token:
            headers["Authorization"] = f"Bearer {token}"

        f.status = "downloading"
        job.status = "downloading"
        with self._client_factory() as client:
            with client.stream("GET", f.url, headers=headers) as r:
                if r.status_code == 416:
                    if offset and (f.size is None or offset >= f.size):
                        f.size = offset
                        self._finalize(job, f, part, final, stop)
                        return
                    part.unlink(missing_ok=True)
                    raise RetryableError("range not satisfiable - restarting file")
                if r.status_code == 429 or r.status_code >= 500:
                    raise RetryableError(f"HTTP {r.status_code}")
                if r.status_code >= 400:
                    raise FatalDownloadError(_describe_status(r.status_code))

                if offset and r.status_code != 206:
                    offset = 0  # server ignored Range: start over
                total = self._total_from_headers(r, offset)
                if total is not None:
                    f.size = total

                if offset == 0 and f.auto_name:
                    better = _filename_from_disposition(r.headers.get("content-disposition"))
                    if better and better != f.rel_path:
                        taken = {x.rel_path for x in job.files if x is not f}
                        if better not in taken:
                            f.rel_path = better
                            final = safe_join(dest, f.rel_path)
                            part = final.with_name(final.name + ".part")
                    f.auto_name = False

                part.parent.mkdir(parents=True, exist_ok=True)
                f.downloaded = offset
                job.error = None
                # iter_bytes() with no chunk size yields data as it arrives, so nothing received
                # is lost if the connection drops (a fixed chunk size buffers up to that size).
                with open(part, "ab" if offset else "wb", buffering=CHUNK) as fh:
                    for chunk in r.iter_bytes():
                        if stop.is_set():
                            return
                        fh.write(chunk)
                        f.downloaded += len(chunk)
                        self._tick(job, len(chunk))
        if stop.is_set():
            return
        if f.size is not None and f.downloaded < f.size:
            raise RetryableError("connection closed before the file was complete")
        if f.size is None:
            f.size = f.downloaded
        self._finalize(job, f, part, final, stop)

    @staticmethod
    def _total_from_headers(r: httpx.Response, offset: int) -> int | None:
        cr = r.headers.get("content-range")
        if r.status_code == 206 and cr and "/" in cr:
            tail = cr.rsplit("/", 1)[1].strip()
            if tail.isdigit():
                return int(tail)
        cl = r.headers.get("content-length")
        if cl and cl.isdigit():
            return int(cl) + (offset if r.status_code == 206 else 0)
        return None

    def _finalize(self, job: DownloadJob, f: FileItem, part: Path, final: Path, stop: threading.Event) -> None:
        size = part.stat().st_size
        if f.size is not None and size != f.size:
            part.unlink(missing_ok=True)
            f.downloaded = 0
            raise RetryableError(f"size mismatch ({size} != {f.size}) - restarting file")
        if f.sha256 and self.settings.get("verify_checksums", True):
            f.status = "verifying"
            job.status = "verifying"
            h = hashlib.sha256()
            with open(part, "rb") as fh:
                while chunk := fh.read(CHUNK * 4):
                    if stop.is_set():
                        return
                    h.update(chunk)
            if h.hexdigest() != f.sha256.lower():
                part.unlink(missing_ok=True)
                f.downloaded = 0
                raise FatalDownloadError("checksum mismatch - partial file removed, resume to retry")
        os.replace(part, final)
        f.size = size
        f.downloaded = size
        f.status = "done"
        f.error = None
        job.status = "downloading"

    def _tick(self, job: DownloadJob, n: int) -> None:
        total = self._session_bytes.get(job.id, 0) + n
        self._session_bytes[job.id] = total
        now = time.time()
        samples = self._samples.setdefault(job.id, deque())
        if not samples or now - samples[-1][0] >= 0.5:
            samples.append((now, total))
            while samples and now - samples[0][0] > 5:
                samples.popleft()
            if len(samples) >= 2:
                t0, b0 = samples[0]
                job.speed = (total - b0) / max(now - t0, 1e-3)
        self.save(force=False)

    @staticmethod
    def _remove_parts(job: DownloadJob) -> None:
        for f in job.files:
            if f.status == "done":
                continue
            try:
                final = safe_join(Path(job.dest_dir), f.rel_path)
                final.with_name(final.name + ".part").unlink(missing_ok=True)
            except (OSError, ValueError):
                pass
            f.downloaded = 0
