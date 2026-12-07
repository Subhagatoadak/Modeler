from __future__ import annotations

import os
import shutil
from pathlib import Path, PurePosixPath

EXTRA_PATHS = [
    str(Path.home() / ".local/bin"),
    "/opt/homebrew/bin",
    "/usr/local/bin",
    str(Path.home() / ".cargo/bin"),
    str(Path.home() / ".npm-global/bin"),
]


def tool_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for child processes: a sane PATH, no inherited virtualenv."""
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    parts = env.get("PATH", "").split(os.pathsep)
    for p in EXTRA_PATHS:
        if p not in parts:
            parts.append(p)
    env["PATH"] = os.pathsep.join(x for x in parts if x)
    env["PYTHONUNBUFFERED"] = "1"
    if extra:
        env.update({k: v for k, v in extra.items() if v is not None})
    return env


def which(name: str) -> str | None:
    return shutil.which(name, path=tool_env()["PATH"])


def safe_join(base: Path, rel: str) -> Path:
    """Join a relative POSIX path onto base, refusing anything that escapes it."""
    pure = PurePosixPath(rel.replace("\\", "/"))
    if pure.is_absolute() or any(part in ("..", "") for part in pure.parts) or not pure.parts:
        raise ValueError(f"unsafe path: {rel!r}")
    target = base.joinpath(*pure.parts)
    base_r = base.resolve()
    if base_r not in target.resolve().parents and target.resolve() != base_r:
        raise ValueError(f"unsafe path: {rel!r}")
    return target


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total
