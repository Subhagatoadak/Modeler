import hashlib
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real ~/.modeler during tests."""
    monkeypatch.setenv("MODELER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MODELER_SECRET_STORE", "file")  # never read or write the real keychain
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf-cache"))  # never link from the real HF cache
    for k in ("HF_TOKEN", "GEMINI_API_KEY", "RUNPOD_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    yield


class FileServer:
    """Local HTTP server with Range support and a switch to drop connections mid-file."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.drop_after: dict[str, int] = {}  # path -> bytes to send before dropping (once)
        self.drop_range: dict[tuple[str, str], int] = {}  # (path, Range header) -> bytes before dropping (once)
        self.ignore_range = False
        self.status: dict[str, int] = {}
        self.requests: list[tuple[str, str | None]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.requests.append((self.path, self.headers.get("Range")))
                if self.path in outer.status:
                    self.send_response(outer.status[self.path])
                    self.end_headers()
                    return
                data = outer.files.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                start, end = 0, len(data) - 1
                rng = self.headers.get("Range")
                if rng and not outer.ignore_range:
                    a, _, b = rng.split("=")[1].partition("-")
                    start = int(a)
                    end = min(int(b), len(data) - 1) if b else len(data) - 1
                    if start >= len(data):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.end_headers()
                        return
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                else:
                    self.send_response(200)
                body = data[start:end + 1]
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                cut = outer.drop_after.pop(self.path, None)
                if cut is None:
                    cut = outer.drop_range.pop((self.path, rng), None)
                if cut is not None:
                    self.wfile.write(body[:cut])
                    self.wfile.flush()
                    self.close_connection = True  # FIN mid-body, like a dropped link
                    return
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def add(self, path: str, size: int) -> tuple[bytes, str]:
        data = os.urandom(size)
        self.files[path] = data
        return data, hashlib.sha256(data).hexdigest()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def server():
    s = FileServer()
    yield s
    s.close()
