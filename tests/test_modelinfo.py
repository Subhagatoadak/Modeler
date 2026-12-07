"""Model insight: what a model is, which engines can run it, refusing bad launches, smoke-testing endpoints,
AI tips and the Try proxy. Gemini and model servers are faked."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from modeler import deploy, gemini, modelinfo, server

MINILM = {"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384}
QWEN = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"}


def make_model(root, config, files=("model.safetensors",)):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config))
    for f in files:
        (root / f).write_text("{}" if f.endswith(".json") else "x")
    return root


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(deploy.EndpointRegistry, "_watch", lambda self, ep: None)
    a = server.create_app(token="t")
    return a, TestClient(a, headers={"x-modeler-token": "t"})


def fake_server(routes: dict):
    """routes: path -> (status, json body)."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self._send(200, {"data": [{"id": "m"}]})

        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self._send(*routes.get(self.path, (404, {"error": "nope"})))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}/v1", seen, srv


# ----------------------------------------------------------------------------- classification
def test_sentence_transformer_is_embeddings_and_not_mlx(tmp_path):
    p = make_model(tmp_path / "all-MiniLM-L6-v2", MINILM, ("model.safetensors", "modules.json"))
    info = modelinfo.inspect_local(str(p), "apple")
    assert info["task"] == "embeddings"
    assert info["engines"]["mlx"]["ok"] is False and info["engines"]["tasks"]["ok"] is True
    assert info["recommended"] == "tasks" and info["usage"] == "POST /v1/embeddings"
    # even without modules.json a bare BertModel is an encoder, not a chat model
    q = make_model(tmp_path / "bert", MINILM)
    assert modelinfo.inspect_local(str(q), "apple")["task"] == "embeddings"


def test_chat_model_runs_on_mlx(tmp_path):
    p = make_model(tmp_path / "qwen", QWEN)
    info = modelinfo.inspect_local(str(p), "apple")
    assert info["task"] == "chat" and info["engines"]["mlx"]["ok"] is True and info["recommended"] == "mlx"
    assert info["engines"]["llamacpp"]["ok"] is False  # no GGUF


@pytest.mark.parametrize("cfg,tag,task", [
    ({"architectures": ["T5ForConditionalGeneration"], "model_type": "t5"}, "", "seq2seq"),
    ({"architectures": ["XLMRobertaForSequenceClassification"], "model_type": "xlm-roberta"}, "text-ranking", "reranker"),
    ({"architectures": ["DistilBertForSequenceClassification"], "model_type": "distilbert"}, "text-classification", "classifier"),
    ({"architectures": ["WhisperForConditionalGeneration"], "model_type": "whisper"}, "automatic-speech-recognition", "speech"),
    ({"architectures": ["Qwen2VLForConditionalGeneration"], "model_type": "qwen2_vl", "vision_config": {}}, "image-text-to-text", "vision-chat"),
])
def test_repo_classification(cfg, tag, task):
    info = modelinfo.inspect_repo({"id": "org/m", "pipeline_tag": tag}, [{"path": "config.json"}, {"path": "model.safetensors"}], cfg, "apple")
    assert info["task"] == task
    assert info["engines"]["tasks"]["ok"] in (True, None)  # the task server can run every non-chat kind
    assert info["recommended"] == "tasks" or (task == "vision-chat" and info["recommended"])


def test_gguf_without_config_defaults_to_chat(tmp_path):
    g = tmp_path / "m.gguf"
    g.write_bytes(b"x")
    info = modelinfo.inspect_local(str(g), "apple")
    assert info["task"] == "chat" and info["engines"]["llamacpp"]["ok"] is True


# ----------------------------------------------------------------------------- launching
def test_incompatible_launch_is_refused_with_a_suggestion(app, tmp_path):
    _, c = app
    p = make_model(tmp_path / "all-MiniLM-L6-v2", MINILM, ("model.safetensors", "modules.json"))
    r = c.post("/api/deploy/local", json={"path": str(p), "backend": "mlx"})
    assert r.status_code == 409
    d = r.json()["detail"]
    assert d["code"] == "incompatible" and d["suggested"] == "tasks" and "MLX" in d["msg"]


def test_embeddings_launch_on_task_server(app, tmp_path, monkeypatch):
    a, c = app
    p = make_model(tmp_path / "all-MiniLM-L6-v2", MINILM, ("model.safetensors", "modules.json"))
    cmds = []
    real = deploy.local_command

    def spy(backend, path, port, ctx, name, task="chat"):
        cmds.append((backend, task, real(backend, path, port, ctx, name, task)[0]))
        return ["sleep", "30"], f"http://127.0.0.1:{port}/v1", name

    monkeypatch.setattr(deploy, "local_command", spy)
    r = c.post("/api/deploy/local", json={"path": str(p), "backend": "auto"})
    assert r.status_code == 200, r.text
    ep = r.json()
    assert ep["backend"] == "tasks" and ep["task"] == "embeddings"
    backend, task, cmd = cmds[0]
    assert (backend, task) == ("tasks", "embeddings") and "sentence-transformers" in " ".join(cmd)
    # forcing a known-bad pair is allowed (the user asked for it)
    assert c.post("/api/deploy/local", json={"path": str(p), "backend": "mlx", "force": True}).status_code == 200
    for e in list(a.state.modeler.endpoints.endpoints):
        a.state.modeler.endpoints.stop(e)


def test_task_server_script_compiles():
    compile(deploy.TASK_SERVER, "task_server.py", "exec")


def test_explain_failure_reads_mlx_error():
    lines = ["Fetching 10 files", "ValueError: Model type bert not supported."]
    msg = deploy.explain_failure(lines)
    assert "embedding model" in msg and "Task server" in msg
    assert "memory" in deploy.explain_failure(["RuntimeError: CUDA out of memory"])


# ----------------------------------------------------------------------------- health smoke test
def test_smoke_marks_broken_server_as_error():
    url, seen, srv = fake_server({"/v1/chat/completions": (500, {"error": "Model type bert not supported"})})
    try:
        reg = deploy.EndpointRegistry.__new__(deploy.EndpointRegistry)
        ep = deploy.Endpoint(id="e", name="m", kind="local", base_url=url, backend="mlx")
        with pytest.raises(deploy._SmokeFailed):
            reg._smoke(ep, {})
        assert ep.status == "error" and "HTTP 500" in ep.detail
    finally:
        srv.shutdown()


def test_smoke_uses_the_task_route():
    url, seen, srv = fake_server({"/v1/embeddings": (200, {"data": [{"index": 0, "embedding": [0.1, 0.2]}]})})
    try:
        reg = deploy.EndpointRegistry.__new__(deploy.EndpointRegistry)
        ep = deploy.Endpoint(id="e", name="m", kind="local", base_url=url, backend="tasks", task="embeddings")
        assert reg._smoke(ep, {}) is True
        assert seen[0][0] == "/v1/embeddings"
    finally:
        srv.shutdown()


# ----------------------------------------------------------------------------- UI routes
def test_insight_route(app, tmp_path):
    _, c = app
    p = make_model(tmp_path / "mini", MINILM, ("model.safetensors", "modules.json"))
    r = c.post("/api/model/insight", json={"path": str(p)})
    assert r.status_code == 200 and r.json()["task"] == "embeddings"
    assert c.post("/api/model/insight", json={"path": str(tmp_path / "missing")}).status_code == 422


def test_tips_are_generated_once_and_cached(app, tmp_path, monkeypatch):
    a, c = app
    a.state.modeler.settings.update({"gemini_api_key": "k"})
    p = make_model(tmp_path / "mini", MINILM, ("model.safetensors", "modules.json"))
    (p / "README.md").write_text("Use with sentence-transformers. token hf_abcdefghijklmnopqrstuvwx")
    calls = []

    def fake_chat(key, messages, model, system, json_mode=False, **kw):
        calls.append(messages[0]["content"])
        return "## Will it work here?\nYes, with the Task server."

    monkeypatch.setattr(gemini, "chat", fake_chat)
    r1 = c.post("/api/model/tips", json={"path": str(p)}).json()
    assert r1["markdown"].startswith("## Will it work") and r1["provider"] == "gemini" and not r1.get("cached")
    assert '"task": "embeddings"' in calls[0] and "sentence-transformers" in calls[0]
    assert "hf_abcdefghijklmnopqrstuvwx" not in calls[0]
    r2 = c.post("/api/model/tips", json={"path": str(p)}).json()
    assert r2["cached"] and len(calls) == 1
    c.post("/api/model/tips", json={"path": str(p), "refresh": True})
    assert len(calls) == 2


def test_tips_need_a_provider(app, tmp_path):
    _, c = app
    p = make_model(tmp_path / "mini", MINILM)
    r = c.post("/api/model/tips", json={"path": str(p)})
    assert r.status_code == 400


def test_try_proxies_embeddings(app):
    _, c = app
    url, seen, srv = fake_server({"/v1/embeddings": (200, {"data": [{"index": 0, "embedding": [1, 0]}, {"index": 1, "embedding": [0, 1]}]})})
    try:
        ep = c.post("/api/endpoints", json={"name": "emb", "base_url": url, "model": "mini"}).json()
        c.app.state.modeler.endpoints.get(ep["id"]).status = "ready"
        r = c.post(f"/api/endpoints/{ep['id']}/try", json={"route": "embeddings", "payload": {"input": ["a", "b"]}})
        assert r.status_code == 200 and len(r.json()["data"]) == 2
        assert seen[0] == ("/v1/embeddings", {"input": ["a", "b"], "model": "mini"})
        assert c.post(f"/api/endpoints/{ep['id']}/try", json={"route": "../admin"}).status_code == 422
    finally:
        srv.shutdown()


def test_config_only_download_is_flagged(tmp_path):
    p = make_model(tmp_path / "flan-t5-xxl", {"architectures": ["T5ForConditionalGeneration"], "model_type": "t5"},
                   ("model.safetensors.index.json",))
    info = modelinfo.inspect_local(str(p), "apple")
    assert info["task"] == "seq2seq" and info["weights_missing"] and info["recommended"] is None
    assert "weight files are not here" in info["tips"][0]


def test_lora_adapter_needs_its_base(tmp_path):
    p = tmp_path / "colqwen"
    p.mkdir()
    (p / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "vidore/colqwen2.5-base", "peft_type": "LORA"}))
    (p / "adapter_model.safetensors").write_text("x")
    info = modelinfo.inspect_local(str(p), "apple")
    assert info["task"] == "adapter" and info["base_model"] == "vidore/colqwen2.5-base"
    assert info["recommended"] is None and not any(v["ok"] for v in info["engines"].values())
    assert "vidore/colqwen2.5-base" in info["tips"][0]


def test_recommend_never_picks_a_missing_engine():
    assert modelinfo._recommend("unknown", {"mlx": {"ok": None, "why": ""}}) is None
