"""Persistent settings stored in ~/.modeler/settings.json (mode 600)."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any


def app_dir() -> Path:
    d = Path(os.environ.get("MODELER_HOME") or Path.home() / ".modeler")
    d.mkdir(parents=True, exist_ok=True)
    return d


SECRET_KEYS = ("hf_token", "gemini_api_key", "runpod_api_key")
ENV_FALLBACKS = {
    "hf_token": "HF_TOKEN",
    "gemini_api_key": "GEMINI_API_KEY",
    "runpod_api_key": "RUNPOD_API_KEY",
}

DEFAULTS: dict[str, Any] = {
    "download_dir": str(Path.home() / "Models"),
    "hf_token": "",
    "hf_endpoint": "https://huggingface.co",
    "gemini_api_key": "",
    "gemini_model": "gemini-2.5-flash",
    "runpod_api_key": "",
    "max_concurrent_downloads": 2,
    "verify_checksums": True,
    "default_agent": "claude",
    "claude_permission_mode": "acceptEdits",
    "llama_cpp_dir": "",
    "update_dir": "",
    "auto_check_updates": True,
}


class Settings:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else app_dir() / "settings.json"
        self._lock = threading.Lock()
        self._data: dict[str, Any] = dict(DEFAULTS)
        if self.path.exists():
            try:
                stored = json.loads(self.path.read_text())
                if isinstance(stored, dict):
                    self._data.update({k: v for k, v in stored.items() if k in DEFAULTS})
            except (OSError, ValueError):
                pass

    def get(self, key: str, default: Any = None) -> Any:
        value = self._data.get(key, default)
        if key in ENV_FALLBACKS and not value:
            value = os.environ.get(ENV_FALLBACKS[key], "") or default
        return value

    def update(self, patch: dict[str, Any]) -> None:
        with self._lock:
            for key, value in patch.items():
                if key not in DEFAULTS:
                    continue
                if key in SECRET_KEYS and value is None:
                    continue  # unchanged
                expected = type(DEFAULTS[key])
                if expected is bool:
                    value = bool(value)
                elif expected is int:
                    value = int(value)
                elif expected is str:
                    value = str(value).strip()
                self._data[key] = value
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(self._data, fh, indent=2)
        os.replace(tmp, self.path)

    def public(self) -> dict[str, Any]:
        """Settings safe to send to the UI: secrets are masked."""
        out: dict[str, Any] = {}
        for key in DEFAULTS:
            value = self.get(key)
            if key in SECRET_KEYS:
                out[key] = {"set": bool(value), "hint": ("…" + value[-4:]) if value else ""}
            else:
                out[key] = value
        return out
