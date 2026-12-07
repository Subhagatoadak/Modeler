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
