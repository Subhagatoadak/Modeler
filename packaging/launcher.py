"""PyInstaller entry point for the packaged desktop app."""

import os
import sys
from pathlib import Path

# Apps launched from Finder / a desktop launcher have no usable console: log to ~/.modeler/modeler.log.
if getattr(sys, "frozen", False) and "--headless" not in sys.argv:
    log_dir = Path(os.environ.get("MODELER_HOME") or Path.home() / ".modeler")
    log_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = open(log_dir / "modeler.log", "a", buffering=1)

from modeler.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
