"""Background subprocess jobs with streamed, incrementally-readable logs."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

from .util import tool_env

MAX_LINES = 20_000
Transform = Callable[[str], "str | list[str] | None"]


@dataclass
class Job:
    id: str
    kind: str
    title: str
    cmd: list[str]
    cwd: str | None
    status: str = "running"  # running, succeeded, failed, cancelled
    returncode: int | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    meta: dict = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)
    base: int = 0  # index of lines[0] in the full log
    proc: subprocess.Popen | None = None
    cancelled: bool = False
    on_cancel: Callable[["Job"], None] | None = None  # remote jobs (no local process)

    def summary(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
            "returncode": self.returncode, "started": self.started, "ended": self.ended,
            "cwd": self.cwd, "meta": {k: v for k, v in self.meta.items() if not callable(v)},
            "log_lines": self.base + len(self.lines),
            "last_line": self.lines[-1] if self.lines else "",
        }


class JobRunner:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def _append(self, job: Job, text: str) -> None:
        with self._lock:
            job.lines.append(text.rstrip("\n"))
            if len(job.lines) > MAX_LINES:
                drop = len(job.lines) - MAX_LINES
                del job.lines[:drop]
                job.base += drop

    def log(self, job: Job, text: str) -> None:
        for line in text.splitlines() or [""]:
            self._append(job, line)

    def start(
        self,
        kind: str,
        title: str,
        cmd: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        transform: Transform | None = None,
        meta: dict | None = None,
        on_exit: Callable[[Job], None] | None = None,
    ) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind=kind, title=title, cmd=cmd, cwd=cwd, meta=meta or {})
        with self._lock:
            self.jobs[job.id] = job
        self.log(job, f"$ {' '.join(cmd)}")
        try:
            job.proc = subprocess.Popen(
                cmd, cwd=cwd, env=tool_env(env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, bufsize=1, errors="replace", start_new_session=True,
            )
        except OSError as exc:
            self.log(job, f"✖ could not start: {exc}")
            job.status, job.ended = "failed", time.time()
            if on_exit:
                on_exit(job)
            return job

        def pump() -> None:
            assert job.proc and job.proc.stdout
            for raw in job.proc.stdout:
                out = transform(raw) if transform else raw
                if out is None:
                    continue
                for item in out if isinstance(out, list) else [out]:
                    self.log(job, item)
            job.returncode = job.proc.wait()
            job.ended = time.time()
            if job.cancelled:
                job.status = "cancelled"
            else:
                job.status = "succeeded" if job.returncode == 0 else "failed"
            self.log(job, f"── finished: {job.status} (exit {job.returncode}) in {job.ended - job.started:.0f}s")
            if on_exit:
                try:
                    on_exit(job)
                except Exception as exc:  # pragma: no cover - defensive
                    self.log(job, f"on_exit error: {exc}")

        threading.Thread(target=pump, daemon=True, name=f"job-{job.id}").start()
        return job

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if not job:
            raise KeyError(job_id)
        return job

    def logs(self, job_id: str, since: int = 0) -> dict:
        job = self.get(job_id)
        with self._lock:
            start = max(since - job.base, 0)
            lines = job.lines[start:]
            nxt = job.base + len(job.lines)
        return {"lines": lines, "next": nxt, "status": job.status, "returncode": job.returncode, "truncated": since < job.base}

    def start_remote(self, kind: str, title: str, meta: dict | None = None,
                     on_cancel: Callable[[Job], None] | None = None) -> Job:
        """A job driven by someone else (e.g. a RunPod pod): log lines and the final status are pushed in."""
        job = Job(id=uuid.uuid4().hex[:10], kind=kind, title=title, cmd=[], cwd=None, meta=meta or {}, on_cancel=on_cancel)
        with self._lock:
            self.jobs[job.id] = job
        return job

    def run_python(self, kind: str, title: str, fn: Callable[[Job], None], meta: dict | None = None) -> Job:
        """Run fn(job) in a thread as a job. fn logs with self.log(job, ...) and should check job.cancelled;
        an exception fails the job, returning normally succeeds it."""
        job = self.start_remote(kind, title, meta, on_cancel=lambda j: setattr(j, "cancelled", True))

        def go() -> None:
            try:
                fn(job)
            except Exception as exc:  # noqa: BLE001 - the job log is where errors surface
                self.log(job, f"✖ {type(exc).__name__}: {exc}")
                self.finish(job, "failed", 1)
                return
            self.finish(job, "cancelled" if job.cancelled else "succeeded", 0)

        threading.Thread(target=go, daemon=True).start()
        return job

    def finish(self, job: Job, status: str, returncode: int | None = None) -> None:
        if job.status != "running":
            return
        job.status, job.returncode, job.ended = status, returncode, time.time()
        self.log(job, f"── finished: {status} in {job.ended - job.started:.0f}s")

    def cancel(self, job_id: str) -> None:
        job = self.get(job_id)
        if job.proc is None and job.on_cancel and job.status == "running":
            job.cancelled = True
            threading.Thread(target=job.on_cancel, args=(job,), daemon=True).start()
            return
        if job.proc and job.proc.poll() is None:
            job.cancelled = True
            try:
                os.killpg(job.proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass

            def hard_kill() -> None:
                time.sleep(5)
                if job.proc and job.proc.poll() is None:
                    try:
                        os.killpg(job.proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass

            threading.Thread(target=hard_kill, daemon=True).start()

    def list(self, kind: str | None = None) -> list[dict]:
        jobs = [j for j in self.jobs.values() if not kind or j.kind == kind]
        return [j.summary() for j in sorted(jobs, key=lambda j: j.started, reverse=True)]

    def shutdown(self) -> None:
        for job in list(self.jobs.values()):
            if job.status == "running":
                self.cancel(job.id)
