"""Persistent settings stored in ~/.modeler/settings.json (mode 600)."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from .secret_store import SecretStore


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
    "gemini_cli_model": "",  # model for the Gemini CLI coding agent; empty = the CLI's default
    "claude_permission_mode": "acceptEdits",
    "llama_cpp_dir": "",
    "update_dir": "",
    "update_github_repo": "",  # owner/name: also look for new versions in its GitHub releases
    "auto_check_updates": True,
    # cost guard
    "monthly_budget": 0.0,  # USD per calendar month across RunPod deployments; 0 = no cap
    "budget_auto_stop": True,  # terminate running pods when the monthly budget is used up
    "idle_stop_minutes": 30,  # default auto-stop for new RunPod deployments; 0 = never
    # downloads
    "parallel_connections": 4,  # connections per large file
    "reuse_hf_cache": True,  # link files already in the Hugging Face cache instead of downloading
    # AI helper (chatbot + "Fix with AI")
    "helper_provider": "auto",  # auto | gemini | endpoint:<id>
    # appearance
    "ui_mode": "light",  # light | dark | auto (follow macOS)
    "ui_palette": "vivid",  # vivid (a colour per section) | aurora | sunset | ocean | forest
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
        # API keys live in the OS keychain when there is one; keys found in settings.json are moved there.
        self.store = SecretStore()
        self._secrets: dict[str, str] = {}
        migrated = False
        for key in SECRET_KEYS:
            in_file = self._data.get(key) or ""
            if self.store.available:
                if in_file and self.store.set(key, in_file):
                    self._data[key] = ""
                    migrated = True
                self._secrets[key] = self.store.get(key) or self._data.get(key) or ""
            else:
                self._secrets[key] = in_file
        if migrated:
            self._save()

    def get(self, key: str, default: Any = None) -> Any:
        value = self._secrets.get(key, "") if key in SECRET_KEYS else self._data.get(key, default)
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
                    value = int(float(value or 0))
                elif expected is float:
                    value = max(0.0, float(value or 0))
                elif expected is str:
                    value = str(value).strip()
                if key in SECRET_KEYS:
                    self._secrets[key] = value
                    if self.store.set(key, value):
                        value = ""  # kept in the keychain, not in the file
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
        out["secret_store"] = self.store.label
        return out
