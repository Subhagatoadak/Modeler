import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from modeler import agents, distill, gemini, quantize, updater
from modeler.jobs import JobRunner
from modeler.server import create_app


# ------------------------------------------------------------------ server
@pytest.fixture
def client(tmp_path):
    from modeler.config import Settings

    s = Settings(tmp_path / "s.json")
    s.update({"download_dir": str(tmp_path / "models")})
    c = TestClient(create_app(s, token="tok"))
    c.headers["x-modeler-token"] = "tok"
    return c


def test_api_requires_token(client):
    assert TestClient(client.app).get("/api/system").status_code == 401
    assert client.get("/api/system").status_code == 200
    assert TestClient(client.app).get("/").status_code == 200  # UI shell is public, API is not


def test_secrets_are_masked(client):
    client.post("/api/settings", json={"gemini_api_key": "AIzaSECRET1234"})
    s = client.get("/api/settings").json()
    assert s["gemini_api_key"] == {"set": True, "hint": "…1234"}
    assert "SECRET" not in json.dumps(s)
    client.post("/api/settings", json={"gemini_api_key": None})  # None keeps it
    assert client.get("/api/settings").json()["gemini_api_key"]["set"]


def test_url_download_end_to_end(client, server, tmp_path):
    data, _ = server.add("/weights.gguf", 120_000)
    r = client.post("/api/downloads", json={"source": "url", "urls": [server.url + "/weights.gguf"]})
    assert r.status_code == 200
    for _ in range(200):
        jobs = client.get("/api/downloads").json()
        if jobs[0]["status"] == "completed":
            break
        time.sleep(0.05)
    assert (tmp_path / "models/weights.gguf").read_bytes() == data
    lib = client.get("/api/library").json()
    assert lib == [] or all("path" in m for m in lib)


def test_analyze_without_key_is_friendly(client):
    r = client.post("/api/analyze", json={"kind": "capacity", "plan": {}})
    assert r.status_code == 400 and "Gemini API key" in r.json()["detail"]


def test_capacity_endpoint_with_spec(client):
    r = client.post("/api/capacity", json={"model": {"spec": {"name": "x", "params_b": 3}}, "usage": {"concurrent_users": 2}})
    assert r.status_code == 200 and r.json()["picks"]


# ------------------------------------------------------------------ jobs & agents
def test_job_runner_streams_and_cancels():
    jr = JobRunner()
    j = jr.start("t", "echo", ["bash", "-c", "echo one; echo two"])
    for _ in range(100):
        if j.status != "running":
            break
        time.sleep(0.05)
    logs = jr.logs(j.id)
    assert j.status == "succeeded" and "one" in logs["lines"] and "two" in logs["lines"]
    assert jr.logs(j.id, since=logs["next"])["lines"] == []

    k = jr.start("t", "sleep", ["sleep", "30"])
    jr.cancel(k.id)
    for _ in range(100):
        if k.status != "running":
            break
        time.sleep(0.05)
    assert k.status == "cancelled"


def test_claude_stream_json_transform():
    lines = [
        {"type": "system", "subtype": "init", "model": "claude-x", "cwd": "/m"},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Editing now"},
                                                      {"type": "tool_use", "name": "Edit", "input": {"file_path": "/m/run.py"}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}},
        {"type": "result", "num_turns": 3, "total_cost_usd": 0.0123},
    ]
    out = [agents.claude_transform(json.dumps(x)) for x in lines]
    assert "claude-x" in out[0]
    assert out[1] == ["Editing now", "⚙ Edit · /m/run.py"]
    assert out[2] == ["  ↳ ok"]
    assert out[3][0].startswith("✔ done · 3 turns · $0.0123")


def test_agent_command_shapes(monkeypatch):
    monkeypatch.setattr(agents, "which", lambda b: f"/bin/{b}")
    c = agents.build_command("claude", "fix it", continue_session=True, permission_mode="nope")
    assert c[:3] == ["/bin/claude", "-p", "fix it"] and "acceptEdits" in c and "--continue" in c
    x = agents.build_command("codex", "fix it")
    assert x[:2] == ["/bin/codex", "exec"] and x[-1] == "fix it"
    monkeypatch.setattr(agents, "which", lambda b: None)
    with pytest.raises(FileNotFoundError):
        agents.build_command("codex", "x")


def test_gemini_helpers(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "run.py").write_text("import torch\nmodel.cuda()\n")
    ctx = gemini.gather_local_context(tmp_path)
    assert "run.py" in ctx and "model.cuda()" in ctx
    assert gemini.extract_agent_prompt("x\n```agent-prompt\nDo the thing\n```\n") == "Do the thing"


# ------------------------------------------------------------------ quantize & distill
def test_quantize_plans(tmp_path):
    src = tmp_path / "Qwen-0.5B"
    src.mkdir()
    p = quantize.build_plan("mlx", str(src), str(tmp_path / "out"), {"bits": 4}, "apple")
    assert p.runnable_here and "mlx_lm.convert" in p.files["quantize_mlx.sh"] and p.output.endswith("Qwen-0.5B-mlx-4bit")
    g = quantize.build_plan("gguf", str(src), str(tmp_path / "out"), {"qtype": "Q5_K_M"}, "cpu")
    assert "convert_hf_to_gguf.py" in g.files["quantize_gguf.sh"] and "Q5_K_M" in g.files["quantize_gguf.sh"]
    a = quantize.build_plan("awq", str(src), str(tmp_path / "out"), {}, "apple")
    assert not a.runnable_here and a.notes
    compile(a.files["quantize_awq.py"], "q.py", "exec")
    written = quantize.write_plan(p)
    assert os.access(written[0], os.X_OK)


def _pipeline(*types, **params):
    nodes = [{"id": f"n{i}", "type": t, "params": params.get(t, {})} for i, t in enumerate(types)]
    edges = [{"from": nodes[i]["id"], "to": nodes[i + 1]["id"]} for i in range(len(nodes) - 1)]
    return {"nodes": nodes, "edges": edges}


def test_distill_compiles_to_valid_python(tmp_path):
    p = _pipeline("dataset", "teacher", "kd_loss", "student", "lora", "trainer", "evaluate", "export", "quantize")
    r = distill.compile_pipeline(p, str(tmp_path / "run"), "apple")
    assert r["ok"], r["errors"]
    compile(r["files"]["distill.py"], "distill.py", "exec")
    assert "--with peft" in r["files"]["run_pipeline.sh"] and "bash quantize.sh" in r["files"]["run_pipeline.sh"]
    cfg = r["files"]["distill.py"].split('CONFIG = json.loads(r"""')[1].split('""")')[0]
    assert json.loads(cfg)["kd_loss"]["alpha"] == 0.5
    distill.write_files(r["out_dir"], r["files"])
    assert (tmp_path / "run/distill.py").exists()


def test_distill_validation():
    errs, _, _ = distill.validate(_pipeline("dataset", "kd_loss", "student", "trainer"))
    assert any("teacher" in e for e in errs)
    errs, warns, _ = distill.validate(_pipeline("dataset", "student", "trainer"))
    assert not errs and any("LoRA" in w for w in warns)
    errs, _, _ = distill.validate(_pipeline("dataset", "teacher", "kd_loss", "student", "trainer",
                                            teacher={"source": "endpoint"}))
    assert any("logits" in e for e in errs)


# ------------------------------------------------------------------ updater
def test_updater_finds_newest_build(tmp_path):
    for name in ("Modeler-0.1.0.dmg", "Modeler-0.3.0-arm64.dmg", "Modeler-0.2.9.dmg", "notes.txt", "Modeler-9.0.0.AppImage"):
        (tmp_path / name).write_text("x")
    r = updater.check(str(tmp_path), ext="dmg", current="0.2.0")
    assert r["available"] and r["latest"] == "0.3.0" and r["file"].endswith("Modeler-0.3.0-arm64.dmg")
    assert not updater.check(str(tmp_path), ext="dmg", current="0.3.0")["available"]
    assert updater.check(str(tmp_path / "nope"))["error"]
    assert updater.parse_version("1.10.0") > updater.parse_version("1.9.9")


def test_gemini_cli_agent(monkeypatch):
    monkeypatch.setattr(agents, "which", lambda b: f"/bin/{b}")
    c = agents.build_command("gemini", "fix it", continue_session=True, permission_mode="acceptEdits", model="gemini-2.5-pro")
    assert c[:3] == ["/bin/gemini", "-p", "fix it"]
    assert c[c.index("--approval-mode") + 1] == "auto_edit" and c[c.index("--output-format") + 1] == "stream-json"
    assert c[-2:] == ["--resume", "latest"] and "--model" in c
    assert agents.build_command("gemini", "x", permission_mode="bypassPermissions")[-1] == "yolo"
    tf = agents.transform_for("gemini")
    events = [
        {"type": "init", "session_id": "s1", "model": "gemini-2.5-pro"},
        {"type": "message", "role": "user", "content": "fix it"},
        {"type": "message", "role": "assistant", "content": "I'll update ", "delta": True},
        {"type": "message", "role": "assistant", "content": "infer.py.", "delta": True},
        {"type": "tool_use", "tool_name": "replace", "parameters": {"file_path": "infer.py"}},
        {"type": "tool_result", "status": "success", "output": "1 edit"},
        {"type": "result", "status": "success", "stats": {"total_tokens": 1234}},
    ]
    out = [tf(json.dumps(e)) for e in events]
    assert "gemini-2.5-pro" in out[0][0] and out[1] is None and out[2] is None and out[3] is None
    assert out[4] == ["I'll update infer.py.", "⚙ replace · infer.py"]
    assert out[5] == ["  ↳ 1 edit"] and out[6] == ["✔ done · 1234 tokens"]
    assert tf("plain warning text") == ["plain warning text"]


def test_gemini_agent_needs_a_key(client, tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "which", lambda b: f"/bin/{b}")
    monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.gemini sign-in either
    r = client.post("/api/agents/run", json={"agent": "gemini", "cwd": str(tmp_path), "prompt": "hi"})
    assert r.status_code == 422 and "Gemini API key" in r.json()["detail"]
    assert any(a["id"] == "gemini" for a in client.get("/api/agents").json())


def test_updater_reports_blocked_folder(tmp_path, monkeypatch):
    from pathlib import Path

    folder = tmp_path / "updates"
    folder.mkdir()

    def denied(self):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(Path, "iterdir", denied)
    r = updater.check(str(folder), ext="dmg", current="0.1.0")
    assert r["blocked"] and not r["available"] and "Privacy & Security" in r["error"]
