"""Data Studio (datasets, knowledge curation, synthetic data, code generators) and Train (fine-tune, neural-network
heads, RunPod uploads). Gemini is faked; nothing talks to RunPod or Hugging Face."""
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from modeler import cloudrun, datasets as ds, deploy, gemini, modelinfo, server, synth, training


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(deploy.EndpointRegistry, "_watch", lambda self, ep: None)
    a = server.create_app(token="t")
    a.state.modeler.settings.update({"download_dir": str(tmp_path / "models")})
    return a, TestClient(a, headers={"x-modeler-token": "t"})


def wait(st, job_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = st.jobs.get(job_id)
        if j.status != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


# ----------------------------------------------------------------------------- formats
@pytest.mark.parametrize("row,fmt", [
    ({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}, "messages"),
    ({"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]}, "messages"),
    ({"instruction": "hi", "input": "", "output": "yo"}, "instruction"),
    ({"prompt": "hi", "completion": "yo"}, "prompt_completion"),
    ({"question": "hi", "answer": "yo"}, "qa"),
])
def test_every_chat_format_becomes_messages(row, fmt):
    assert ds.detect_format(row) == fmt
    msgs = ds.to_messages(row)
    assert [m["role"] for m in msgs][-2:] == ["user", "assistant"] and msgs[-1]["content"] == "yo"


def test_preference_and_text_formats():
    p = ds.to_preference({"prompt": "Q", "chosen": "good", "rejected": "bad"})
    assert p == {"prompt": [{"role": "user", "content": "Q"}], "chosen": "good", "rejected": "bad"}
    chat = ds.to_preference({"chosen": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "good"}],
                             "rejected": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "bad"}]})
    assert chat["prompt"] == [{"role": "user", "content": "Q"}] and chat["rejected"] == "bad"
    assert ds.to_text({"text": "raw"}) == "raw"


def test_parse_records_csv_json_text():
    assert ds.parse_records("a.csv", b"text,label\nhello,pos\nbad,neg\n") == [{"text": "hello", "label": "pos"}, {"text": "bad", "label": "neg"}]
    assert ds.parse_records("a.json", b'{"data": [{"a": 1}]}') == [{"a": 1}]
    assert ds.parse_records("a.txt", b"one\n\ntwo\n") == [{"text": "one"}, {"text": "two"}]
    with pytest.raises(ds.DatasetError):
        ds.parse_records("a.jsonl", b'{"ok": 1}\nnot json\n')


# ----------------------------------------------------------------------------- curation
def test_curation_steps():
    base = "Transformers use attention to weigh every token against every other token in the sequence."
    rows = [
        {"text": base},
        {"text": base.upper().lower()},  # exact duplicate after normalisation
        {"text": base.replace("sequence", "input sequence")},  # near duplicate
        {"text": "short"},
        {"text": "Contact me at jane.doe@example.com or +1 415 555 0134 about the GPU cluster setup please."},
        {"text": "As an AI language model, I cannot help with that request, but here is some general information."},
        {"text": "<p>Gradient descent <b>updates</b> weights step by step using the loss gradient.</p><script>x()</script>"},
        {"text": "La cuisine française est célèbre pour ses sauces, ses pains et ses fromages très variés."},
    ]
    kept, report = ds.curate(rows, {k: {} for k in ds.CURATE_ORDER})
    texts = [r["text"] for r in kept]
    assert any("Transformers use attention" in t for t in texts) and len([t for t in texts if "attention" in t]) == 1
    assert "short" not in texts
    assert any("[EMAIL]" in t and "[PHONE]" in t for t in texts)
    assert not any("As an AI" in t for t in texts)
    assert any(t.startswith("Gradient descent updates") and "<" not in t and "x()" not in t for t in texts)
    assert not any("cuisine" in t for t in texts)  # language filter: English only
    by = {s["step"]: s for s in report["steps"]}
    assert by["dedupe"]["reasons"] == {"exact duplicate": 1, "near duplicate": 1} and report["output"] == len(kept)


def test_chunking_and_ingest(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    para = "Modeler fine-tunes models. " * 30
    (docs / "guide.md").write_text(f"# Guide\n\n{para}\n\n## Part two\n\n{para}")
    (docs / "page.html").write_text("<html><title>Page</title><body><nav>menu</nav><main><p>Knowledge in HTML.</p></main></body></html>")
    with zipfile.ZipFile(docs / "note.docx", "w") as z:
        z.writestr("word/document.xml", "<w:document><w:p><w:t>Word paragraph text</w:t></w:p></w:document>")
    chunks = ds.chunk_text(f"{para}\n\n{para}\n\n{para}", chunk_chars=900, overlap=100)
    assert len(chunks) >= 2 and all(len(c) <= 1000 for c in chunks)
    rows = ds.ingest([str(docs)], chunk_chars=900)
    srcs = {Path(r["source"]).name for r in rows}
    assert srcs == {"guide.md", "page.html", "note.docx"}
    html = next(r for r in rows if r["source"].endswith("page.html"))
    assert html["title"] == "Page" and "Knowledge in HTML." in html["text"] and "menu" not in html["text"]


# ----------------------------------------------------------------------------- dataset routes
def test_import_edit_and_operations(app):
    a, c = app
    lines = "\n".join(json.dumps({"instruction": f"q{i}", "output": f"a{i}"}) for i in range(10))
    r = c.post("/api/datasets/import", json={"kind": "content", "filename": "qa.jsonl", "content": lines, "name": "qa"})
    assert r.json() == {"name": "qa", "rows": 10}
    lst = c.get("/api/datasets").json()["datasets"]
    assert lst[0]["name"] == "qa" and lst[0]["rows"] == 10 and lst[0]["format"] == "instruction"
    assert c.get("/api/datasets/rows", params={"name": "qa", "q": "q7"}).json()["rows"][0]["row"]["output"] == "a7"
    c.post("/api/datasets/rows", json={"name": "qa", "update": {"0": {"instruction": "edited", "output": "x"}}, "delete": [1],
                                      "add": [{"instruction": "new", "output": "y"}]})
    rows = c.get("/api/datasets/rows", params={"name": "qa"}).json()["rows"]
    assert len(rows) == 10 and rows[0]["row"]["instruction"] == "edited" and rows[-1]["row"]["instruction"] == "new"
    conv = c.post("/api/datasets/op", json={"op": "convert", "name": "qa", "target": "messages", "system": "Be brief."}).json()
    first = c.get("/api/datasets/rows", params={"name": conv["name"]}).json()["rows"][0]["row"]
    assert first["messages"][0] == {"role": "system", "content": "Be brief."}
    sp = c.post("/api/datasets/op", json={"op": "split", "name": "qa", "valid_fraction": 0.2}).json()
    assert (sp["train_rows"], sp["valid_rows"]) == (8, 2)
    m = c.post("/api/datasets/op", json={"op": "merge", "names": [sp["train"], sp["valid"]], "to": "all"}).json()
    assert m["rows"] == 10
    st = c.get("/api/datasets/stats", params={"name": "qa"}).json()
    assert st["rows"] == 10 and st["formats"] == {"instruction": 10}
    assert c.post("/api/datasets/op", json={"op": "rename", "name": "qa", "to": "../x"}).status_code == 422


def test_curate_and_knowledge_jobs(app, tmp_path):
    a, c = app
    st = a.state.modeler
    rows = [{"text": "A long enough sentence about neural networks and training data quality."}] * 3 + [{"text": "x"}]
    c.post("/api/datasets/import", json={"kind": "content", "filename": "raw.jsonl", "content": "\n".join(map(json.dumps, rows)), "name": "raw"})
    r = c.post("/api/datasets/curate", json={"name": "raw", "steps": {"length": {"min_chars": 10}, "dedupe": {}}}).json()
    job = wait(st, r["job"]["id"])
    assert job.status == "succeeded" and job.meta["report"]["output"] == 1
    assert c.get("/api/datasets/stats", params={"name": r["name"]}).json()["rows"] == 1
    docs = tmp_path / "kb"
    docs.mkdir()
    (docs / "a.txt").write_text("Our refund policy allows returns within 30 days of purchase with a receipt. Items must be "
                                "unused and in the original packaging. Store credit is offered after 30 days, and gift cards "
                                "are final sale. Contact support to start a return online.")
    r = c.post("/api/knowledge/ingest", json={"sources": [str(docs)], "name": "kb"}).json()
    job = wait(st, r["job"]["id"])
    assert job.status == "succeeded", job.lines
    row = c.get("/api/datasets/rows", params={"name": "kb"}).json()["rows"][0]["row"]
    assert "refund policy" in row["text"] and row["source"].endswith("a.txt")


# ----------------------------------------------------------------------------- synthetic data
def fake_gemini(monkeypatch, make):
    calls = []

    def chat(key, messages, model, system, json_mode=False, temperature=None, max_tokens=None, **kw):
        calls.append(messages[0]["content"])
        return make(messages[0]["content"], len(calls))

    monkeypatch.setattr(gemini, "chat", chat)
    return calls


def test_generate_instructions_dedupes_and_validates(app, monkeypatch, tmp_path):
    a, _ = app
    st = a.state.modeler
    st.settings.update({"gemini_api_key": "k"})

    def make(prompt, n):
        if prompt.startswith("List"):
            return json.dumps({"items": ["refunds", "shipping", "accounts"]})
        return json.dumps({"items": [{"instruction": f"How do I fix issue {n}?", "response": "Restart it."},
                                     {"instruction": "How do I fix issue 1?", "response": "Restart it."},  # duplicate later
                                     {"instruction": "", "response": "missing question"}]})

    fake_gemini(monkeypatch, make)
    out = tmp_path / "gen.jsonl"
    stats = synth.generate(st, {"mode": "instructions", "topic": "support", "count": 4, "per_call": 3, "workers": 1,
                                "system_prompt": "You are support."}, out)
    rows = ds.read_rows(out)
    assert stats["written"] == 4 == len(rows) and stats["invalid"] >= 1 and stats["duplicates"] >= 1
    assert rows[0]["messages"][0] == {"role": "system", "content": "You are support."}
    assert len({r["messages"][1]["content"] for r in rows}) == 4


def test_generate_classification_and_preference(app, monkeypatch, tmp_path):
    a, _ = app
    st = a.state.modeler
    st.settings.update({"gemini_api_key": "k"})

    def make(prompt, n):
        if prompt.startswith("List"):
            return '```json\n{"items": ["t"]}\n```'
        if "label" in prompt:
            return json.dumps({"items": [{"text": f"great {n}", "label": "POSITIVE"}, {"text": f"meh {n}", "label": "unknown"}]})
        return json.dumps({"items": [{"prompt": f"p{n}", "chosen": "good", "rejected": "bad"},
                                     {"prompt": "same", "chosen": "x", "rejected": "x"}]})

    fake_gemini(monkeypatch, make)
    out = tmp_path / "cls.jsonl"
    synth.generate(st, {"mode": "classification", "labels": ["positive", "negative"], "count": 2, "per_call": 2, "workers": 1}, out)
    assert {r["label"] for r in ds.read_rows(out)} == {"positive"}  # case fixed, unknown label rejected
    out = tmp_path / "pref.jsonl"
    synth.generate(st, {"mode": "preference", "count": 2, "per_call": 2, "workers": 1}, out)
    assert all(r["chosen"] != r["rejected"] for r in ds.read_rows(out))


def test_knowledge_qa_uses_passages_and_run_route(app, monkeypatch):
    a, c = app
    st = a.state.modeler
    st.settings.update({"gemini_api_key": "k"})
    c.post("/api/datasets/import", json={"kind": "content", "filename": "kb.jsonl", "name": "kb",
                                        "content": json.dumps({"text": "The warranty lasts 24 months.", "source": "w.pdf"})})
    calls = fake_gemini(monkeypatch, lambda p, n: json.dumps({"items": [{"instruction": f"How long is the warranty? ({n})",
                                                                         "response": "24 months."}]}))
    r = c.post("/api/synth/run", json={"config": {"mode": "knowledge_qa", "source_dataset": "kb", "count": 2, "per_call": 1,
                                                  "workers": 1, "keep_context": True}, "name": "kb-qa"}).json()
    job = wait(st, r["job"]["id"])
    assert job.status == "succeeded", job.lines
    rows = c.get("/api/datasets/rows", params={"name": "kb-qa"}).json()["rows"]
    assert len(rows) == 2 and rows[0]["row"]["source"] == "w.pdf" and rows[0]["row"]["context"].startswith("The warranty")
    assert "The warranty lasts 24 months." in calls[0]
    meta = next(d for d in c.get("/api/datasets").json()["datasets"] if d["name"] == "kb-qa")["meta"]
    assert meta["source"] == "synthetic:knowledge_qa" and meta["stats"]["written"] == 2


def test_ai_score_curation(app, monkeypatch):
    a, c = app
    st = a.state.modeler
    st.settings.update({"gemini_api_key": "k"})
    rows = [{"text": f"row number {i} with enough words to pass"} for i in range(4)]
    c.post("/api/datasets/import", json={"kind": "content", "filename": "r.jsonl", "name": "r", "content": "\n".join(map(json.dumps, rows))})
    fake_gemini(monkeypatch, lambda p, n: json.dumps({"items": [{"i": 0, "score": 5}, {"i": 1, "score": 2, "reason": "vague"},
                                                                {"i": 2, "score": 4}, {"i": 3, "score": 1}]}))
    r = c.post("/api/datasets/curate", json={"name": "r", "steps": {}, "ai": {"enabled": True, "min_score": 3}}).json()
    job = wait(st, r["job"]["id"])
    assert job.meta["report"]["output"] == 2 and job.meta["report"]["examples"][0]["reason"].startswith("AI score 2")


def test_code_generator_runs_locally(app):
    a, c = app
    st = a.state.modeler
    code = synth.CODE_TEMPLATES["math"]["code"]
    r = c.post("/api/synth/code/run", json={"code": code, "n": 15, "seed": 3, "name": "math"}).json()
    job = wait(st, r["job"]["id"], 180)
    assert job.status == "succeeded", "\n".join(job.lines[-20:])
    rows = c.get("/api/datasets/rows", params={"name": "math"}).json()
    assert rows["total"] == 15 and "remainder" in rows["rows"][0]["row"]["messages"][1]["content"]
    assert any(l.startswith("PROGRESS") for l in job.lines)
    bad = c.post("/api/synth/code/run", json={"code": "def nope(:", "n": 1})
    assert bad.status_code == 422 and "line 1" in bad.json()["detail"]
    assert c.post("/api/synth/code/run", json={"code": "x = 1", "n": 1}).json()["detail"].startswith("the generator must define")
    assert c.post("/api/synth/code/run", json={"code": code, "packages": "faker; rm -rf /"}).status_code == 422


def test_ai_writes_generator(app, monkeypatch):
    a, c = app
    a.state.modeler.settings.update({"gemini_api_key": "k"})
    fake_gemini(monkeypatch, lambda p, n: "```python\n# packages: faker\nfrom faker import Faker\n\ndef generate(ctx):\n    pass\n```")
    r = c.post("/api/synth/code/ai", json={"description": "fake addresses"}).json()
    assert r["packages"] == "faker" and r["code"].startswith("# packages: faker") and "```" not in r["code"]


# ----------------------------------------------------------------------------- training
def ds_file(c, name="chat"):
    rows = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]} for i in range(5)]
    c.post("/api/datasets/import", json={"kind": "content", "filename": f"{name}.jsonl", "name": name, "content": "\n".join(map(json.dumps, rows))})


def test_compile_finetune_torch_and_mlx(app, tmp_path):
    a, c = app
    ds_file(c)
    cfg = {"base": "Qwen/Qwen2.5-0.5B-Instruct", "dataset": {"name": "chat"}, "objective": "sft", "method": "lora"}
    r = c.post("/api/train/compile", json={"kind": "finetune", "config": cfg, "out_dir": str(tmp_path / "run"), "write": True}).json()
    assert r["ok"], r
    compile(r["files"]["train.py"], "train.py", "exec")
    conf = json.loads(r["files"]["train_config.json"])
    assert conf["dataset"]["files"][0].endswith("datasets/chat.jsonl") and conf["output"]["dir"] == str(tmp_path / "run")
    assert "peft>=0.12" in r["files"]["run_train.sh"] and (tmp_path / "run" / "modeler_data.py").exists()
    mlx = training.compile_finetune({**cfg, "engine": "mlx"}, str(tmp_path / "m"), "apple", ds.root_dir(a.state.modeler.settings))
    assert mlx["ok"] and "mlx_lm.lora -c mlx_config.yaml" in mlx["files"]["run_train.sh"] and "mlx_lm.fuse" in mlx["files"]["run_train.sh"]
    assert '"rank": 16' in mlx["files"]["mlx_config.yaml"] and "mask_prompt: true" in mlx["files"]["mlx_config.yaml"]
    compile(mlx["files"]["prepare_mlx.py"], "p", "exec")
    bad = training.compile_finetune({**cfg, "engine": "mlx", "objective": "dpo"}, str(tmp_path / "x"), "apple", ds.root_dir(a.state.modeler.settings))
    assert not bad["ok"] and "DPO" in bad["errors"][0]
    missing = c.post("/api/train/compile", json={"kind": "finetune", "config": {**cfg, "dataset": {"name": "nope"}}}).json()
    assert not missing["ok"] and "not found" in missing["errors"][0]


def test_mlx_prep_writes_mlx_format(app, tmp_path):
    a, c = app
    ds_file(c)
    root = ds.root_dir(a.state.modeler.settings)
    r = training.compile_finetune({"base": "org/m", "engine": "mlx", "dataset": {"name": "chat"}, "system_prompt": "S",
                                   "train": {"batch_size": 2, "epochs": 2}}, str(tmp_path / "m"), "apple", root)
    assert r["ok"], r
    training.write_files(str(tmp_path / "m"), r["files"])
    p = subprocess.run([sys.executable, "prepare_mlx.py"], cwd=tmp_path / "m", capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    train = [json.loads(l) for l in (tmp_path / "m" / "data" / "train.jsonl").read_text().splitlines()]
    assert train[0]["messages"][0] == {"role": "system", "content": "S"} and (tmp_path / "m" / "data" / "valid.jsonl").exists()
    valid = (tmp_path / "m" / "data" / "valid.jsonl").read_text().splitlines()
    assert len(valid) >= 2  # mlx-lm needs at least one full validation batch
    assert int((tmp_path / "m" / "data" / "iters").read_text()) == len(train) * 2 // 2  # train rows * 2 epochs / batch 2


def test_compile_head_and_param_count(app, tmp_path):
    a, c = app
    rows = [{"text": f"t{i}", "label": "a" if i % 2 else "b"} for i in range(8)]
    c.post("/api/datasets/import", json={"kind": "content", "filename": "cls.jsonl", "name": "cls", "content": "\n".join(map(json.dumps, rows))})
    layers = [{"type": "linear", "out": 64}, {"type": "activation", "fn": "gelu"}, {"type": "residual_mlp", "hidden": 32},
              {"type": "dropout", "p": 0.2}]
    r = c.post("/api/train/compile", json={"kind": "head", "config": {"base": "sentence-transformers/all-MiniLM-L6-v2",
                                                                      "layers": layers, "dataset": {"name": "cls"}}}).json()
    assert r["ok"], r
    for f in ("train_head.py", "modeler_head.py"):
        compile(r["files"][f], f, "exec")
    assert training.head_params(layers, 384, 2) == (384 * 64 + 64) + (64 * 32 + 32 + 32 * 64 + 64 + 128) + (64 * 2 + 2)
    bad = c.post("/api/train/compile", json={"kind": "head", "config": {"base": "x", "layers": [{"type": "conv"}], "dataset": {"name": "cls"}}}).json()
    assert not bad["ok"] and "unknown type" in bad["errors"][0]


def test_head_model_is_a_task_server_classifier(tmp_path):
    d = tmp_path / "head"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"architectures": ["BertModel"], "model_type": "bert"}))
    (d / "model.safetensors").write_text("x")
    (d / "modeler_head.json").write_text(json.dumps({"task": "classification", "labels": ["neg", "pos"], "base": "mini"}))
    info = modelinfo.inspect_local(str(d), "apple")
    assert info["task"] == "classifier" and info["recommended"] == "tasks" and info["head"]["labels"] == ["neg", "pos"]
    compile(deploy.TASK_SERVER, "task_server.py", "exec")


def test_runpod_train_spec_uploads_local_dataset(app, tmp_path):
    a, c = app
    ds_file(c)
    root = ds.root_dir(a.state.modeler.settings)
    spec = cloudrun.train_spec("finetune", {"base": "Qwen/Qwen2.5-0.5B-Instruct", "dataset": {"name": "chat"}, "method": "qlora"}, root)
    (rel, local), = spec["uploads"].items()
    assert local.endswith("chat.jsonl") and rel == "data/name-chat.jsonl"
    conf = json.loads(spec["files"]["out/Qwen2.5-0.5B-Instruct-ft/train_config.json"])
    assert conf["dataset"]["files"] == [f"{cloudrun.WORK}/uploads/data/name-chat.jsonl"]
    assert "bitsandbytes" in spec["files"]["out/Qwen2.5-0.5B-Instruct-ft/run_train.sh"]
    assert spec["result"] == f"{cloudrun.WORK}/result/Qwen2.5-0.5B-Instruct-ft" and "mv " in spec["files"]["run.sh"]
    with pytest.raises(cloudrun.CloudRunError):
        cloudrun.train_spec("finetune", {"base": "/Users/me/model", "dataset": {"name": "chat"}}, root)


def test_pod_upload_roundtrip(tmp_path):
    """The pod's job server accepts chunked uploads, and CloudRunner._upload resumes from the saved offset."""
    work = tmp_path / "pod"
    work.mkdir()
    (work / "serve.py").write_text(cloudrun.SERVE_PY)
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    env = {**os.environ, "MODELER_TOKEN": "tok", "MODELER_RESULT": str(work / "result"), "MODELER_PORT": str(port)}
    proc = subprocess.Popen([sys.executable, str(work / "serve.py")], env=env)
    try:
        root = f"http://127.0.0.1:{port}/tok"
        for _ in range(100):
            try:
                httpx.get(f"{root}/status", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.05)
        data = tmp_path / "big.jsonl"
        data.write_bytes(os.urandom(300_000))

        class Reg:
            def _save(self):
                pass

        class Jobs:
            def log(self, job, msg):
                pass

        runner = cloudrun.CloudRunner.__new__(cloudrun.CloudRunner)
        runner.registry, runner.jobs = Reg(), Jobs()
        runner.UPLOAD_CHUNK = 100_000
        ep = type("E", (), {})()
        ep.launch = {"uploads": {"data/x.jsonl": str(data)}, "uploaded": False}
        with httpx.Client() as client:
            assert runner._upload(client, root, ep, None)
            assert httpx.put(f"{root}/upload/../../etc/passwd", content=b"x").status_code in (400, 404)
            assert httpx.put("http://127.0.0.1:%d/wrong/upload/a" % port, content=b"x").status_code == 404
        assert (work / "uploads" / "data" / "x.jsonl").read_bytes() == data.read_bytes()
        assert (work / "uploads.done").exists() and ep.launch["uploaded"] and ep.launch["upload_offsets"]["data/x.jsonl"] == 300_000
    finally:
        proc.terminate()
