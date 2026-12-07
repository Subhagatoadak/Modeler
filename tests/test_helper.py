"""AI helper: diagnoses (Fix with AI), the chatbot stream, provider choice and one-click relaunch.
Gemini and RunPod are faked; the "your endpoint" provider is a local fake OpenAI-compatible server."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from modeler import deploy, gemini, helper, runpod, server


def fake_openai(reply: str):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "m"}]}).encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            self.send_response(200)
            if body.get("stream"):
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for w in reply.split(" "):
                    self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': w + ' '}}]})}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}/v1", seen, srv


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(deploy.EndpointRegistry, "_watch", lambda self, ep: None)
    a = server.create_app(token="t")
    return a, TestClient(a, headers={"x-modeler-token": "t"})


def sse(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            out.append(json.loads(line[5:]))
    return out


def test_redact_hides_tokens():
    s = helper.redact("export HF_TOKEN=hf_abcdefghijklmnopqrstuvwx and Authorization: Bearer abcdefghijklmnop12345 AIzaSyA1234567890abcdefghijk")
    assert "hf_abcdefghijklmnopqrstuvwx" not in s and "abcdefghijklmnop12345" not in s and "AIzaSyA1234567890abcdefghijk" not in s
    assert s.count("[redacted]") == 3


def test_validate_action_whitelist():
    assert helper.validate_action({"type": "open", "page": "settings"}, "any") == {"type": "open", "page": "settings"}
    assert helper.validate_action({"type": "open", "page": "../etc"}, "any") is None
    assert helper.validate_action({"type": "shell", "cmd": "rm -rf ~"}, "endpoint_local") is None
    assert helper.validate_action({"type": "resume_download"}, "endpoint_local") is None
    a = helper.validate_action({"type": "relaunch", "changes": {"ctx": 4096, "backend": "nope", "evil": 1}}, "endpoint_local")
    assert a == {"type": "relaunch", "changes": {"ctx": 4096}}
    a = helper.validate_action({"type": "relaunch", "changes": {"gpu_id": "NVIDIA A40", "gpu_count": 2, "max_model_len": 4096,
                                                                "quantization": "awq", "model": "org/m-AWQ"}}, "endpoint_runpod")
    assert a["changes"] == {"gpu_id": "NVIDIA A40", "gpu_count": 2, "max_model_len": 4096, "quantization": "awq", "model": "org/m-AWQ"}
    assert helper.validate_action({"type": "relaunch", "changes": {"gpu_id": "Fake GPU", "gpu_count": 99}}, "endpoint_runpod") is None
    # relaunch only applies to endpoints
    assert helper.validate_action({"type": "relaunch", "changes": {"ctx": 4096}}, "download") is None


def test_diagnose_failed_job_with_gemini(app, monkeypatch):
    a, c = app
    st = a.state.modeler
    st.settings.update({"gemini_api_key": "AIzaFAKEKEYFAKEKEYFAKEKEY12", "hf_token": "hf_secretsecretsecretsecret"})
    job = st.jobs.start("serve", "vLLM server", ["bash", "-c",
                        "echo 'loading hf_secretsecretsecretsecret'; echo 'ValueError: max seq len 131072 larger than KV cache 43120'; exit 1"])
    while job.status == "running":
        time.sleep(0.02)
    calls = []

    def fake_chat(key, messages, model, system, json_mode=False, **kw):
        calls.append({"key": key, "messages": messages, "system": system, "json_mode": json_mode})
        return json.dumps({"summary": "The context is too long for this GPU.", "cause": "KV cache holds 43120 tokens",
                           "confidence": "high", "fixes": [
                               {"title": "Lower max context", "detail": "Use 32768.", "action": {"type": "open", "page": "deploy"}},
                               {"title": "Run a shell command", "detail": "x", "action": {"type": "shell", "cmd": "rm -rf /"}}]})

    monkeypatch.setattr(gemini, "chat", fake_chat)
    r = c.post("/api/helper/diagnose", json={"kind": "job", "id": job.id})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["summary"].startswith("The context") and d["confidence"] == "high" and d["provider"] == "gemini"
    assert d["fixes"][0]["action"] == {"type": "open", "page": "deploy"}
    assert d["fixes"][1]["action"] is None  # not on the whitelist
    sent = calls[0]["messages"][0]["content"]
    assert calls[0]["json_mode"] and "KV cache 43120" in sent
    assert "hf_secretsecretsecretsecret" not in sent and "AIzaFAKE" not in sent  # tokens never leave the machine


def test_diagnose_needs_a_provider(app):
    _, c = app
    st = c.app.state.modeler
    job = st.jobs.start("x", "t", ["true"])
    r = c.post("/api/helper/diagnose", json={"kind": "job", "id": job.id})
    assert r.status_code == 400 and "Gemini API key" in r.json()["detail"]


def test_chat_streams_from_your_endpoint_with_app_snapshot(app):
    a, c = app
    url, seen, srv = fake_openai("Open [Deploy](#/deploy) and lower the context.")
    try:
        ep = c.post("/api/endpoints", json={"name": "my-llm", "base_url": url}).json()
        a.state.modeler.endpoints.get(ep["id"]).status = "ready"
        provs = c.get("/api/helper/providers").json()
        assert provs["active"] == f"endpoint:{ep['id']}"  # no Gemini key → falls back to the running endpoint
        r = c.post("/api/helper/chat", json={"messages": [{"role": "user", "content": "why is my pod slow?"}], "page": "deploy"})
        events = sse(r.text)
        assert events[0] == {"provider": f"endpoint:{ep['id']}"}
        assert "".join(e.get("t", "") for e in events).strip() == "Open [Deploy](#/deploy) and lower the context."
        system = seen[0]["messages"][0]
        assert system["role"] == "system" and '"current_page": "deploy"' in system["content"] and "my-llm" in system["content"]
    finally:
        srv.shutdown()


def test_chat_error_is_streamed(app, monkeypatch):
    a, c = app
    a.state.modeler.settings.update({"gemini_api_key": "k"})

    def boom(*a, **kw):
        raise gemini.GeminiError("Gemini API error 429: quota")
        yield  # pragma: no cover

    monkeypatch.setattr(gemini, "stream_chat", boom)
    events = sse(c.post("/api/helper/chat", json={"messages": [{"role": "user", "content": "hi"}]}).text)
    assert events[-1] == {"error": "Gemini API error 429: quota"}


def test_relaunch_runpod_with_ai_changes(app, monkeypatch):
    a, c = app
    st = a.state.modeler
    st.settings.update({"runpod_api_key": "k"})
    made, gone = [], []
    monkeypatch.setattr(runpod, "create_vllm_pod", lambda key, **kw: (made.append(kw), {"id": f"p{len(made)}"})[1])
    monkeypatch.setattr(runpod, "terminate_pod", lambda key, pod_id: gone.append(pod_id))
    old = st.endpoints.launch_runpod("k", model="org/m", gpu_type_id="NVIDIA RTX A5000", gpu_count=1, max_model_len=32768,
                                     hf_token="", cloud_type="SECURE", quantization=None, price_hr=0.27)
    r = c.post(f"/api/endpoints/{old.id}/relaunch", json={"changes": {"max_model_len": 8192, "quantization": "awq",
                                                                      "model": "org/m-AWQ", "rm": "-rf"}})
    assert r.status_code == 200, r.text
    assert gone == ["p1"] and made[-1]["max_model_len"] == 8192 and made[-1]["quantization"] == "awq"
    assert made[-1]["model"] == "org/m-AWQ" and made[-1]["gpu_type_id"] == "NVIDIA RTX A5000"
    new = st.endpoints.get(r.json()["id"])
    assert new.price_hr == pytest.approx(0.27) and old.id not in st.endpoints.endpoints
    assert c.post(f"/api/endpoints/{new.id}/relaunch", json={"changes": {"gpu_count": 50}}).status_code == 422


def test_relaunch_local_keeps_model_and_changes_context(app, monkeypatch, tmp_path):
    a, c = app
    st = a.state.modeler
    launched = []
    real = deploy.EndpointRegistry.launch_local

    def fake_local(self, path, backend, system_kind, port=None, ctx=8192, force=False):
        launched.append((path, backend, ctx))
        monkeypatch.setattr(deploy, "local_command", lambda b, p, port, ctx, name, task="chat": (["sleep", "30"], f"http://127.0.0.1:{port}/v1", name))
        return real(self, path, backend, system_kind, port, ctx)

    monkeypatch.setattr(deploy.EndpointRegistry, "launch_local", fake_local)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    ep = st.endpoints.launch_local(str(model), "llamacpp", "apple", None, 32768)
    r = c.post(f"/api/endpoints/{ep.id}/relaunch", json={"changes": {"ctx": 4096}})
    assert r.status_code == 200, r.text
    assert launched[-1] == (str(model), "llamacpp", 4096)
    for e in list(st.endpoints.endpoints):
        st.endpoints.stop(e)


def test_playground_advice_streams_with_conversation_context(app, monkeypatch):
    a, c = app
    st = a.state.modeler
    st.settings.update({"gemini_api_key": "k"})
    ep = st.endpoints.add_custom("qwen-7b", "http://127.0.0.1:9/v1", "qwen", "")
    seen = []

    def fake_stream(key, messages, model, system, **kw):
        seen.append((system, messages))
        yield "### Verdict\n⚠️ Answers are cut off.\n"
        yield "```settings\n{\"max_tokens\": 2048}\n```"

    monkeypatch.setattr(gemini, "stream_chat", fake_stream)
    body = {"system_prompt": "You are terse.", "temperature": 1.4, "max_tokens": 64,
            "sides": [{"label": "A", "endpoint_id": ep.id, "metrics": {"tokens_per_sec": 31.5},
                       "messages": [{"role": "user", "content": "Explain KV cache"},
                                    {"role": "assistant", "content": "The KV cache stores keys and"}]}],
            "question": "why does it stop mid-sentence?"}
    events = sse(c.post("/api/helper/advice", json=body).text)
    assert events[0] == {"provider": "gemini"}
    assert "".join(e.get("t", "") for e in events).startswith("### Verdict")
    system, msgs = seen[0]
    sent = msgs[0]["content"]
    assert "senior LLM engineer" in system and "`settings`" in system
    assert "Explain KV cache" in sent and '"max_tokens": 64' in sent and "qwen-7b" in sent and "31.5" in sent
    assert "why does it stop mid-sentence?" in sent
    # nothing to review yet → a clear 400
    r = c.post("/api/helper/advice", json={"sides": [{"label": "A", "endpoint_id": ep.id, "messages": []}]})
    assert r.status_code == 400 and "Chat with a model first" in r.json()["detail"]
