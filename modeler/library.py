"""Scan folders for downloaded models."""

from __future__ import annotations

import json
import os
from pathlib import Path

WEIGHT_EXT = {".safetensors": "safetensors", ".gguf": "gguf", ".bin": "pytorch", ".pt": "pytorch",
              ".pth": "pytorch", ".onnx": "onnx", ".npz": "mlx"}


def _describe(d: Path) -> dict | None:
    try:
        entries = list(d.iterdir())
    except OSError:
        return None
    files = [e for e in entries if e.is_file() and not e.name.endswith(".part")]
    formats, size, ggufs = set(), 0, []
    for f in files:
        try:
            size += f.stat().st_size
        except OSError:
            continue
        fmt = WEIGHT_EXT.get(f.suffix)
        if fmt:
            formats.add(fmt)
        if f.suffix == ".gguf":
            ggufs.append(f.name)
    has_config = (d / "config.json").exists()
    if not formats and not has_config:
        return None
    meta = {}
    if (d / ".modeler.json").exists():
        try:
            meta = json.loads((d / ".modeler.json").read_text())
        except (OSError, ValueError):
            pass
    is_mlx = False
    if has_config:
        try:
            cfg = json.loads((d / "config.json").read_text())
            is_mlx = "quantization" in cfg and "safetensors" in formats
        except (OSError, ValueError):
            cfg = {}
    if is_mlx:
        formats.add("mlx")
    return {
        "name": d.name,
        "path": str(d),
        "size": size,
        "formats": sorted(formats),
        "gguf_files": sorted(ggufs),
        "repo": meta.get("repo"),
        "has_code": any(f.suffix == ".py" for f in files),
        "partial": any(e.name.endswith(".part") for e in entries),
        "modified": max((f.stat().st_mtime for f in files), default=0),
    }


def scan(roots: list[str], max_depth: int = 3) -> list[dict]:
    seen, out = set(), []
    for root in roots:
        base = Path(root).expanduser()
        if not base.is_dir():
            continue
        for current, dirs, _files in os.walk(base):
            depth = len(Path(current).relative_to(base).parts)
            dirs[:] = [x for x in dirs if not x.startswith(".") and x not in ("__pycache__", "node_modules")]
            if depth >= max_depth:
                dirs[:] = []
            p = Path(current)
            if p == base or str(p) in seen:
                continue
            info = _describe(p)
            if info:
                seen.add(str(p))
                out.append(info)
                dirs[:] = []  # a model folder - don't descend further
    return sorted(out, key=lambda m: m["modified"], reverse=True)


def disk_usage(roots: list[str], models: list[dict]) -> list[dict]:
    """Free/total space per drive holding a library folder, plus how much of it the models use."""
    import shutil

    out, seen = [], set()
    for root in roots:
        base = Path(root).expanduser()
        probe = base
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        try:
            dev = probe.stat().st_dev
            du = shutil.disk_usage(probe)
        except OSError:
            continue
        used = sum(m["size"] for m in models if m["path"].startswith(str(base)))
        if dev in seen:
            for d in out:
                if d["dev"] == dev:
                    d["models_bytes"] += used
                    d["roots"].append(str(base))
            continue
        seen.add(dev)
        out.append({"dev": dev, "roots": [str(base)], "free": du.free, "total": du.total, "models_bytes": used})
    for d in out:
        d.pop("dev")
    return out


def move_to_trash(path: str) -> str:
    """Move a model folder/file to the user's Trash (recoverable). Returns where it went."""
    import shutil
    import subprocess
    import sys
    import time

    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(path)
    if sys.platform == "darwin":
        trash = Path.home() / ".Trash"
        try:
            same_drive = p.stat().st_dev == trash.stat().st_dev
        except OSError:
            same_drive = False
        if same_drive:
            dest = trash / p.name
            if dest.exists():
                dest = trash / f"{p.name} {time.strftime('%H.%M.%S')}"
            shutil.move(str(p), str(dest))
            return str(dest)
        # another drive: ask Finder, which uses that drive's own .Trashes folder
        script = f'tell application "Finder" to delete (POSIX file {json.dumps(str(p))} as alias)'
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise OSError(r.stderr.strip() or "Finder could not move it to the Trash")
        return "Trash"
    gio = shutil.which("gio")
    if gio:
        r = subprocess.run([gio, "trash", str(p)], capture_output=True, text=True, timeout=60)
        if r.returncode == 0:
            return "Trash"
    # freedesktop.org trash spec fallback (home drive)
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "Trash"
    (base / "files").mkdir(parents=True, exist_ok=True)
    (base / "info").mkdir(parents=True, exist_ok=True)
    name = p.name
    while (base / "files" / name).exists():
        name = f"{p.name}.{time.strftime('%H%M%S')}"
    (base / "info" / f"{name}.trashinfo").write_text(
        f"[Trash Info]\nPath={p}\nDeletionDate={time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    shutil.move(str(p), str(base / "files" / name))
    return str(base / "files" / name)
