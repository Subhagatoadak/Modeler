"""Entry point: start the local API server and open the desktop window."""

from __future__ import annotations

import argparse
import secrets
import socket
import sys
import threading
import time
import webbrowser

import uvicorn

from .config import Settings
from .server import create_app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="modeler", description="Modeler - AI model studio")
    ap.add_argument("--browser", action="store_true", help="open in the default browser instead of a desktop window")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--headless", action="store_true", help="only run the API server and print its URL (for testing)")
    args = ap.parse_args(argv)

    token = secrets.token_urlsafe(24)
    app = create_app(Settings(), token)
    port = args.port or _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            sys.exit("server failed to start")
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}/?t={token}"

    window_ok = False
    if args.headless:
        print(f"MODELER_URL {url}", flush=True)
        try:
            while thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        server.should_exit = True
        return
    if not args.browser:
        try:
            import webview

            window = webview.create_window("Modeler", url, width=1440, height=920, min_size=(1100, 700),
                                           background_color="#07080f")
            app.state.modeler.window = window
            window_ok = True
            webview.start()
        except Exception as exc:  # no GUI backend available -> fall back to the browser
            if window_ok:
                raise
            print(f"Desktop window unavailable ({exc}); opening in your browser.")
    if not window_ok:
        print(f"Modeler running at {url}  (Ctrl+C to quit)")
        webbrowser.open(url)
        try:
            while thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    server.should_exit = True
    thread.join(timeout=10)


if __name__ == "__main__":
    main()
