"""Detect the local machine: chip, memory, GPUs, disk and installed tools."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import psutil

from .util import which

# Memory bandwidth (GB/s) and fp16 TFLOPS of Apple Silicon GPUs (approximate, top bin).
APPLE_CHIPS = {
    "M1": (68, 2.6), "M1 Pro": (200, 5.2), "M1 Max": (400, 10.4), "M1 Ultra": (800, 21.0),
    "M2": (100, 3.6), "M2 Pro": (200, 6.8), "M2 Max": (400, 13.6), "M2 Ultra": (800, 27.2),
    "M3": (100, 4.1), "M3 Pro": (150, 7.4), "M3 Max": (400, 16.4), "M3 Ultra": (819, 28.0),
    "M4": (120, 4.3), "M4 Pro": (273, 9.2), "M4 Max": (546, 18.4), "M5": (153, 6.0),
    "M5 Pro": (300, 12.0), "M5 Max": (600, 24.0),
}

TOOLS = ["claude", "codex", "gemini", "uv", "uvx", "llama-server", "llama-quantize", "ollama", "nvidia-smi", "docker", "git"]


def _run(cmd: list[str], timeout: float = 4.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=1)
def _static_info() -> dict:
    info: dict = {
        "os": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.release(),
        "arch": platform.machine(),
        "cpu": platform.processor() or platform.machine(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "gpus": [],
    }
    ram_gb = psutil.virtual_memory().total / 1e9
    info["ram_gb"] = round(ram_gb, 1)

    if info["os"] == "Darwin" and info["arch"] == "arm64":
        chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).replace("Apple ", "").strip() or "Apple Silicon"
        info["cpu"] = f"Apple {chip}"
        bw, tflops = APPLE_CHIPS.get(chip, (100, 4.0))
        usable = ram_gb * (0.67 if ram_gb <= 36 else 0.75)
        info["kind"] = "apple"
        info["accelerator"] = {
            "name": f"Apple {chip} GPU (Metal)",
            "memory_gb": round(ram_gb, 1),
            "usable_gb": round(usable, 1),
            "bandwidth_gbs": bw,
            "tflops": tflops,
            "unified": True,
        }
        return info

    smi = which("nvidia-smi")
    if smi:
        out = _run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[1].replace(".", "").isdigit():
                info["gpus"].append({"name": parts[0], "memory_gb": round(float(parts[1]) / 1024, 1)})
    if info["gpus"]:
        from .capacity import lookup_gpu

        total = sum(g["memory_gb"] for g in info["gpus"])
        ref = lookup_gpu(info["gpus"][0]["name"])
        info["kind"] = "cuda"
        info["accelerator"] = {
            "name": f'{len(info["gpus"])}x {info["gpus"][0]["name"]}',
            "memory_gb": round(total, 1),
            "usable_gb": round(total * 0.9, 1),
            "bandwidth_gbs": (ref.bandwidth_gbs if ref else 500) * len(info["gpus"]),
            "tflops": (ref.tflops if ref else 50) * len(info["gpus"]),
            "unified": False,
        }
    else:
        info["kind"] = "cpu"
        info["accelerator"] = {
            "name": "CPU only",
            "memory_gb": round(ram_gb, 1),
            "usable_gb": round(ram_gb * 0.6, 1),
            "bandwidth_gbs": 50,
            "tflops": 1.0,
            "unified": True,
        }
    return info


def _disk(path: str | None) -> dict | None:
    if not path:
        return None
    p = Path(path).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        u = shutil.disk_usage(p)
    except OSError:
        return None
    return {"path": str(Path(path).expanduser()), "free_gb": round(u.free / 1e9, 1), "total_gb": round(u.total / 1e9, 1)}


def system_info(download_dir: str | None = None) -> dict:
    info = dict(_static_info())
    vm = psutil.virtual_memory()
    info["ram_available_gb"] = round(vm.available / 1e9, 1)
    info["cpu_percent"] = psutil.cpu_percent(interval=None)
    info["disk"] = _disk(download_dir)
    info["tools"] = {t: bool(which(t)) for t in TOOLS}
    info["hostname"] = platform.node().split(".")[0]
    info["user"] = os.environ.get("USER", "")
    return info


def summary_for_llm(info: dict) -> dict:
    keys = ("os", "os_version", "arch", "cpu", "cores_physical", "ram_gb", "ram_available_gb", "kind", "accelerator", "gpus", "disk", "tools")
    return {k: info.get(k) for k in keys}
