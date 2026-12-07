"""Where API keys live: the macOS Keychain, the Linux Secret Service, or (fallback) settings.json.

Backends are picked explicitly instead of through keyring's entry-point discovery, which does not
survive PyInstaller bundling. ``MODELER_SECRET_STORE=file`` forces the settings-file fallback
(used by the tests so they never touch the real keychain); ``=keyring`` uses whatever backend
``keyring.get_keyring()`` returns (used by tests with an in-memory backend).
"""

from __future__ import annotations

import os
import sys

SERVICE = "Modeler"


class SecretStore:
    def __init__(self) -> None:
        self.backend = None
        self.label = "settings file"
        mode = os.environ.get("MODELER_SECRET_STORE", "auto").lower()
        if mode == "file":
            return
        try:
            import keyring

            if mode == "keyring":
                self.backend = keyring.get_keyring()
            elif sys.platform == "darwin":
                from keyring.backends import macOS

                self.backend = macOS.Keyring()
            elif sys.platform.startswith("linux"):
                from keyring.backends import SecretService

                kr = SecretService.Keyring()
                kr.priority  # raises if no Secret Service (no D-Bus session, no gnome-keyring/kwallet)
                self.backend = kr
        except Exception:
            self.backend = None
        if self.backend is not None:
            self.label = {"darwin": "macOS Keychain"}.get(sys.platform, "system keyring") if mode != "keyring" else "keyring"

    @property
    def available(self) -> bool:
        return self.backend is not None

    def get(self, key: str) -> str:
        if not self.backend:
            return ""
        try:
            return self.backend.get_password(SERVICE, key) or ""
        except Exception:
            return ""

    def set(self, key: str, value: str) -> bool:
        """Store (or delete, for an empty value). Returns False when the backend refused."""
        if not self.backend:
            return False
        try:
            if value:
                self.backend.set_password(SERVICE, key, value)
            else:
                try:
                    self.backend.delete_password(SERVICE, key)
                except Exception:
                    pass  # nothing stored
            return True
        except Exception:
            return False
