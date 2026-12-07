"""Load test an OpenAI-compatible endpoint, compare with the planner, and calibrate the planner.

A test sends `users` concurrent streaming chat requests (for `rounds` rounds) and measures what each
user actually sees: time to first token and decode speed (tokens/s after the first token).
The planner's prediction for the same hardware, precision, prompt size and concurrency is computed
next to it; "calibrate" stores measured/predicted per GPU type (or "local") and the planner applies it.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import httpx

from . import capacity
from .config import app_dir

PROMPT_WORDS = ("Write a detailed, well structured explanation of how large language models generate text, "
                "covering tokenization, attention, the key-value cache, sampling and batching on GPUs. ")


def _prompt(tokens: int) -> str:
    # ~0.75 words per token for English; pad the instruction to roughly the requested prompt size
    words = PROMPT_WORDS.split()
    need = max(len(words), int(tokens * 0.75))
    return " ".join((words * (need // len(words) + 1))[:need])


def one_request(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int,
                timeout: float = 600) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    body = {"model": model or "default", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.7, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True}
    t0 = time.perf_counter()
    first = None
    chunks = 0
    usage_tokens = None
    with httpx.Client(timeout=httpx.Timeout(30, read=timeout)) as c:
        with c.stream("POST", f"{base_url}/chat/completions", json=body, headers=headers) as r:
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.read().decode(errors='replace')[:200]}")
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if obj.get("usage") and obj["usage"].get("completion_tokens"):
                    usage_tokens = obj["usage"]["completion_tokens"]
                for ch in obj.get("choices") or []:
                    if (ch.get("delta") or {}).get("content"):
                        chunks += 1
                        if first is None:
                            first = time.perf_counter()
    end = time.perf_counter()
    tokens = usage_tokens or chunks
    if first is None:
        raise RuntimeError("no tokens received")
    decode = end - first
    return {"ttft_s": first - t0, "tokens": tokens, "seconds": end - t0,
            "tps": (tokens - 1) / decode if tokens > 1 and decode > 0 else 0.0}


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def run_load_test(target: Callable[[], tuple[str, str, str]], users: int, rounds: int, prompt_tokens: int,
                  max_tokens: int, progress: Callable[[int, int], None] | None = None) -> dict:
    """`target()` returns (base_url, api_key, model) for the next request (lets groups round-robin)."""
    prompt = _prompt(prompt_tokens)
    results: list[dict] = []
    errors: list[str] = []
    lock = threading.Lock()
    total = users * rounds
    t0 = time.perf_counter()

    def user_loop():
        for _ in range(rounds):
            try:
                base, key, model = target()
                res = one_request(base, key, model, prompt, max_tokens)
                with lock:
                    results.append(res)
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                with lock:
                    errors.append(str(exc)[:200])
            if progress:
                progress(len(results) + len(errors), total)

    threads = [threading.Thread(target=user_loop, daemon=True) for _ in range(users)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    tps = [r["tps"] for r in results if r["tps"] > 0]
    ttft = [r["ttft_s"] for r in results]
    return {
        "users": users, "rounds": rounds, "prompt_tokens": prompt_tokens, "max_tokens": max_tokens,
        "requests": len(results), "errors": len(errors), "error_samples": errors[:3],
        "per_user_tps": statistics.median(tps) if tps else 0.0,
        "per_user_tps_p10": _pct(tps, 0.1),
        "ttft_p50_s": _pct(ttft, 0.5), "ttft_p90_s": _pct(ttft, 0.9),
        "aggregate_tps": sum(r["tokens"] for r in results) / wall if wall else 0.0,
        "wall_s": wall,
    }


# ---------------------------------------------------------------------------- prediction & calibration
QUANT_PRECISION = {"fp8": "fp8", "awq": "int4", "gptq": "int4", None: "bf16", "": "bf16"}


def predict(spec: capacity.ModelSpec, hardware: dict, precision: str, users: int, prompt_tokens: int,
            max_tokens: int) -> dict:
    """Uncalibrated planner prediction for this test. hardware = {"bandwidth_gbs", "tflops"}."""
    usage = capacity.UsageProfile(concurrent_users=users, prompt_tokens=prompt_tokens, output_tokens=max_tokens,
                                  context_tokens=prompt_tokens + max_tokens)
    return capacity._decode_perf(spec, usage, precision, hardware["bandwidth_gbs"], hardware["tflops"], users)


def gpu_hardware(gpu_type_id: str, count: int) -> tuple[str, dict] | None:
    gpu = capacity.lookup_gpu(gpu_type_id)
    if not gpu:
        return None
    eff = 1.0 if count <= 1 else 0.85 ** __import__("math").log2(count)
    return gpu.id, {"bandwidth_gbs": gpu.bandwidth_gbs * count * eff, "tflops": gpu.tflops * count * eff}


def calibration_path() -> Path:
    return app_dir() / "calibration.json"


def load_calibration() -> dict:
    try:
        return json.loads(calibration_path().read_text())
    except (OSError, ValueError):
        return {}


def save_calibration(key: str, measured: float, predicted: float, note: str = "") -> dict:
    """Record one measured/predicted sample; the factor is the median of the last 5 samples."""
    if measured <= 0 or predicted <= 0:
        raise ValueError("need a positive measured and predicted speed")
    data = load_calibration()
    entry = data.get(key) or {"samples": []}
    entry["samples"] = (entry["samples"] + [{"ratio": measured / predicted, "t": time.time(), "note": note}])[-5:]
    entry["factor"] = max(0.25, min(2.0, statistics.median(s["ratio"] for s in entry["samples"])))
    data[key] = entry
    calibration_path().write_text(json.dumps(data, indent=1))
    return entry


def reset_calibration(key: str | None = None) -> None:
    data = load_calibration()
    if key:
        data.pop(key, None)
    else:
        data = {}
    calibration_path().write_text(json.dumps(data, indent=1))


def factors() -> dict[str, float]:
    return {k: v.get("factor", 1.0) for k, v in load_calibration().items()}


class BenchRunner:
    def __init__(self):
        self.runs: dict[str, dict] = {}

    def start(self, label: str, target: Callable[[], tuple[str, str, str]], users: int, rounds: int,
              prompt_tokens: int, max_tokens: int, prediction: Callable[[], dict | None] | None = None,
              meta: dict | None = None) -> dict:
        run = {"id": uuid.uuid4().hex[:10], "label": label, "status": "running", "done": 0, "total": users * rounds,
               "result": None, "prediction": None, "error": None, "meta": meta or {}, "started": time.time()}
        self.runs[run["id"]] = run

        def go():
            try:
                def prog(done, total):
                    run["done"], run["total"] = done, total
                run["result"] = run_load_test(target, users, rounds, prompt_tokens, max_tokens, prog)
                if run["result"]["requests"] == 0:
                    raise RuntimeError("every request failed: " + "; ".join(run["result"]["error_samples"]))
                if prediction:
                    try:
                        run["prediction"] = prediction()
                    except Exception as exc:  # prediction is optional
                        run["prediction"] = {"error": str(exc)[:200]}
                run["status"] = "done"
            except Exception as exc:
                run["status"], run["error"] = "error", str(exc)[:300]

        threading.Thread(target=go, daemon=True).start()
        return run

    def get(self, run_id: str) -> dict:
        run = self.runs.get(run_id)
        if not run:
            raise KeyError(run_id)
        return run
