"""Cost guard, scaling a running deployment, autoscaling, load tests/calibration, quality check,
INT4 repo finder, GitHub updates, Library trash and keychain storage. RunPod is always mocked."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from modeler import bench, capacity, deploy, hf, library, quality, runpod, updater
from modeler.config import Settings
from modeler.deploy import EndpointRegistry
from modeler.jobs import JobRunner

from test_planning import LLAMA8B


# ---------------------------------------------------------------------------- fixtures
@pytest.fixture
def reg(tmp_path, monkeypatch):
    counter = {"n": 0}
    terminated = []

    def fake_create(api_key, *, name, **kw):
        counter["n"] += 1
        return {"id": f"pod{counter['n']}"}

    monkeypatch.setattr(runpod, "create_vllm_pod", fake_create)
    monkeypatch.setattr(runpod, "terminate_pod", lambda key, pod_id: terminated.append(pod_id))
    monkeypatch.setattr(EndpointRegistry, "_watch", lambda self, ep: None)
    r = EndpointRegistry(JobRunner(), tmp_path / "endpoints.json")
    r.terminated = terminated
    return r


class FakeSettings(dict):
    def get(self, k, d=None):
        return super().get(k, d)


def launch(r, replicas=1, price=2.0, **kw):
    return r.launch_runpod("k", model="org/m", gpu_type_id="NVIDIA A40", gpu_count=1, max_model_len=4096, hf_token="",
                           cloud_type="SECURE", quantization=None, price_hr=price, replicas=replicas, **kw)


def ready(r, ep, at):
    for m in r.members_of(ep):
        m.status, m.ready_at = "ready", at


# ---------------------------------------------------------------------------- cost guard
def test_spend_and_budget_block_launch(reg):
    ep = launch(reg, price=2.0)
    ep.created -= 3600  # running for an hour
    assert ep.spent() == pytest.approx(2.0, rel=0.01)
    st = reg.budget_status(10)
    assert st["spent"] == pytest.approx(2.0, rel=0.01) and st["burn_hr"] == 2.0 and st["hours_left"] == pytest.approx(4, rel=0.02)
    with pytest.raises(deploy.BudgetError):
        launch(reg, price=9.0, budget=10)  # 2 spent + (2 + 9)/h > 10
    reg.stop(ep.id, "k")
    assert reg.ledger.month_total() == pytest.approx(2.0, rel=0.01)  # terminated spend is remembered
    assert json.loads(reg.ledger.path.read_text())


def test_budget_cap_stops_everything(reg):
    a, b = launch(reg, price=3.0), launch(reg, replicas=2, price=4.0)
    for e in reg.running_pods():
        e.created -= 7200
    reg.tick(FakeSettings(monthly_budget=10.0, budget_auto_stop=True, runpod_api_key="k"))
    assert reg.endpoints == {} and len(reg.terminated) == 3
    assert any("budget" in e["text"] for e in reg.events)


def test_idle_auto_stop_and_activity(reg, monkeypatch):
    ep = launch(reg, idle_stop_min=30)
    now = time.time()
    ready(reg, ep, now - 40 * 60)
    ep.last_used = now - 5 * 60  # used recently -> kept
    monkeypatch.setattr(EndpointRegistry, "fetch_metrics", staticmethod(lambda e: None))
    s = FakeSettings(runpod_api_key="k")
    reg.tick(s, now)
    assert ep.id in reg.endpoints
    ep.last_used = None  # never used since it became ready 40 min ago
    reg.tick(s, now)
    assert ep.id not in reg.endpoints and reg.terminated == ["pod1"]


def test_metrics_count_as_activity(reg, monkeypatch):
    ep = launch(reg, idle_stop_min=30)
    now = time.time()
    ready(reg, ep, now - 60 * 60)
    ep.metrics = {"requests_total": 5}
    monkeypatch.setattr(EndpointRegistry, "fetch_metrics",
                        staticmethod(lambda e: {"running": 0, "waiting": 0, "requests_total": 9}))
    reg.tick(FakeSettings(runpod_api_key="k"), now)  # requests came in through the proxy URL directly
    assert ep.id in reg.endpoints and ep.last_used == now


def test_parse_vllm_metrics():
    text = """# HELP vllm:num_requests_running x
vllm:num_requests_running{model_name="m"} 3.0
vllm:num_requests_waiting{model_name="m"} 2.0
vllm:request_success_total{finished_reason="stop",model_name="m"} 10.0
vllm:request_success_total{finished_reason="length",model_name="m"} 4.0
"""
    assert deploy.parse_vllm_metrics(text) == {"running": 3.0, "waiting": 2.0, "requests_total": 14.0}


# ---------------------------------------------------------------------------- scaling
def test_scale_single_pod_up_and_down(reg):
    ep = launch(reg, price=2.0)
    g = reg.scale(ep.id, 3, "k")
    assert g.kind == "group" and len(g.members) == 3 and g.price_hr == pytest.approx(6.0)
    assert [reg.endpoints[m].name for m in g.members] == ["modeler-m", "modeler-m-1", "modeler-m-2"]
    assert all(reg.endpoints[m].api_key == ep.api_key for m in g.members)  # one key for the whole group
    reg.endpoints[g.members[0]].status = "ready"
    g = reg.scale(g.id, 1, "k")
    assert g.members == [ep.id]  # pods still booting are removed first; the serving one stays
    assert sorted(reg.terminated) == ["pod2", "pod3"]
    assert [e["id"] for e in reg.list()] == [g.id]


def test_scale_respects_budget(reg):
    ep = launch(reg, price=2.0)
    with pytest.raises(deploy.BudgetError):
        reg.scale(ep.id, 5, "k", budget=5.0)  # 2/h now + 4 more pods at 2/h > 5 left
    assert len(reg.running_pods()) == 1


def test_autoscale_up_on_queue_and_down_when_quiet(reg):
    g = launch(reg, replicas=2, price=4.0)
    g.autoscale = {"enabled": True, "min": 1, "max": 3, "target": 8}
    now = time.time()
    ready(reg, g, now - 3600)
    s = FakeSettings(runpod_api_key="k")
    busy = {"running": 8, "waiting": 3, "requests_total": 0}
    reg.fetch_metrics = lambda e: dict(busy)
    reg.tick(s, now)
    assert len(g.members) == 3
    reg.tick(s, now + 60)
    assert len(g.members) == 3  # new pod still booting + cooldown
    ready(reg, g, now)
    quiet = {"running": 0, "waiting": 0, "requests_total": 0}
    reg.fetch_metrics = lambda e: dict(quiet)
    t = now + deploy.AUTOSCALE_COOLDOWN + 10
    reg.tick(s, t)
    assert len(g.members) == 3  # low load must last a while first
    reg.tick(s, t + deploy.AUTOSCALE_DOWN_AFTER + 1)
    assert len(g.members) == 2


# ---------------------------------------------------------------------------- load test + calibration
class FakeLLM:
    """OpenAI-compatible streaming server: `tokens` chunks, `delay` seconds apart."""

    def __init__(self, tokens=20, delay=0.005):
        outer = self
        self.calls = 0

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                outer.calls += 1
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body["stream"] and body["messages"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for _ in range(tokens):
                    time.sleep(delay)
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
                    self.wfile.flush()
                self.wfile.write(('data: ' + json.dumps({"choices": [], "usage": {"completion_tokens": tokens}}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


def test_load_test_measures_speed():
    llm = FakeLLM(tokens=21, delay=0.01)
    res = bench.run_load_test(lambda: (llm.url, "", "m"), users=3, rounds=2, prompt_tokens=64, max_tokens=21)
    assert res["requests"] == 6 and res["errors"] == 0 and llm.calls == 6
    assert 40 < res["per_user_tps"] < 110  # 20 tokens over ~0.2 s
    assert res["ttft_p50_s"] < 0.5 and res["aggregate_tps"] > 0


def test_calibration_changes_the_plan():
    spec = capacity.spec_from_config(LLAMA8B, params=8.03e9)
    usage = capacity.UsageProfile(concurrent_users=8, target_tokens_per_sec=25)
    base = capacity.plan(spec, usage, None)
    gpu_id = base["picks"]["best_value"]["gpu_id"]
    entry = bench.save_calibration(gpu_id, measured=30, predicted=60)
    assert entry["factor"] == 0.5
    slow = capacity.plan(spec, usage, None, calibration=bench.factors())
    o1 = next(o for o in base["options"] if o["gpu_id"] == gpu_id and o["precision"] == base["picks"]["best_value"]["precision"])
    o2 = next(o for o in slow["options"] if o["gpu_id"] == gpu_id and o["precision"] == o1["precision"])
    assert o2["calibrated"] and o2["price_hr"] >= o1["price_hr"]  # slower GPU -> same or pricier setup
    gpu = capacity.lookup_gpu(gpu_id)
    same_shape = [capacity._gpu_option(spec, usage, gpu, 1, o1["precision"], cal) for cal in (1.0, 0.5)]
    assert same_shape[1]["max_users_per_replica"] < same_shape[0]["max_users_per_replica"]
    assert same_shape[1]["per_user_tps"] < same_shape[0]["per_user_tps"]
    assert any("Calibrated" in a for a in slow["assumptions"])
    bench.reset_calibration(gpu_id)
    assert bench.factors() == {}


def test_bench_api_against_custom_endpoint(tmp_path):
    from fastapi.testclient import TestClient
    from modeler.server import create_app

    llm = FakeLLM(tokens=8)
    app = create_app(Settings(tmp_path / "s.json"), token="t")
    with TestClient(app) as c:
        h = {"x-modeler-token": "t"}
        ep = c.post("/api/endpoints", json={"name": "fake", "base_url": llm.url, "model": "m"}, headers=h).json()
        run = c.post(f"/api/endpoints/{ep['id']}/bench", json={"users": 2, "rounds": 1, "max_tokens": 16}, headers=h).json()
        for _ in range(100):
            run = c.get(f"/api/bench/{run['id']}", headers=h).json()
            if run["status"] != "running":
                break
            time.sleep(0.05)
        assert run["status"] == "done" and run["result"]["requests"] == 2 and run["prediction"] is None
        assert c.post("/api/calibration", json={"run_id": run["id"]}, headers=h).status_code == 422
        assert c.get("/api/costs", headers=h).json()["spent"] == 0


# ---------------------------------------------------------------------------- quality check
def test_quality_check_with_fake_llama_perplexity(tmp_path, monkeypatch):
    fake = tmp_path / "llama-perplexity"
    fake.write_text('#!/bin/bash\ncase "$2" in *base*) p=6.50;; *) p=7.00;; esac\n'
                    'echo "chunk 1"\necho "Final estimate: PPL = $p +/- 0.1"\n')
    fake.chmod(0o755)
    monkeypatch.setattr(quality, "which", lambda name: str(fake))
    (tmp_path / "base.gguf").write_bytes(b"x")
    (tmp_path / "new-q4.gguf").write_bytes(b"x")
    out = tmp_path / "qc"
    plan = quality.build(str(tmp_path / "base.gguf"), str(tmp_path / "new-q4.gguf"), str(out), "apple")
    assert plan["runtimes"] == {"baseline": "gguf", "candidate": "gguf"} and not plan["notes"]
    quality.write(str(out), plan["files"])
    jobs = JobRunner()
    job = jobs.start("quality", "q", plan["cmd"], cwd=str(out))
    for _ in range(100):
        if job.status != "running":
            break
        time.sleep(0.05)
    res = quality.parse(job.lines)
    assert job.status == "succeeded", job.lines
    assert res["baseline_ppl"] == 6.5 and res["candidate_ppl"] == 7.0 and res["score"] == pytest.approx(92.9)
    assert compile(plan["files"]["ppl.py"], "ppl.py", "exec")
    assert len(quality.EVAL_TEXT.split()) > 1000  # enough tokens for several 256-token windows


def test_quality_runtime_detection(tmp_path):
    hfdir = tmp_path / "hf"
    hfdir.mkdir()
    (hfdir / "config.json").write_text("{}")
    assert quality.model_runtime(str(hfdir), "apple")[0] == "mlx"
    assert quality.model_runtime(str(hfdir), "cuda")[0] == "torch"
    with pytest.raises(ValueError):
        quality.model_runtime(str(tmp_path), "cpu")


# ---------------------------------------------------------------------------- INT4 repo finder
def test_find_quantized_ranking(monkeypatch):
    results = [
        {"id": "someone/Qwen2.5-7B-Instruct-AWQ", "downloads": 900},
        {"id": "Qwen/Qwen2.5-7B-Instruct-AWQ", "downloads": 100},
        {"id": "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8", "downloads": 500},
        {"id": "x/Qwen2.5-7B-Instruct-AWQ-GGUF", "downloads": 9999},
        {"id": "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", "downloads": 50},
    ]
    monkeypatch.setattr(hf.HFClient, "search", lambda self, q, limit=24, filter_tag=None, sort="downloads": results)
    ids = [m["id"] for m in hf.HFClient().find_quantized("Qwen/Qwen2.5-7B-Instruct")]
    assert ids == ["Qwen/Qwen2.5-7B-Instruct-AWQ", "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", "someone/Qwen2.5-7B-Instruct-AWQ"]


# ---------------------------------------------------------------------------- GitHub updates
def test_github_release_check(monkeypatch):
    release = {"tag_name": "v0.3.0", "body": "notes", "html_url": "https://example/rel", "assets": [
        {"name": "Modeler-0.3.0-x86_64.AppImage", "browser_download_url": "u1", "size": 1},
        {"name": "Modeler-0.3.0-aarch64.AppImage", "browser_download_url": "u2", "size": 2},
        {"name": "Modeler-0.3.0-arm64.dmg", "browser_download_url": "u3", "size": 3},
    ]}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            ok = self.path == "/repos/me/modeler/releases/latest"
            self.send_response(200 if ok else 404)
            self.end_headers()
            if ok:
                self.wfile.write(json.dumps(release).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(updater, "GITHUB_API", f"http://127.0.0.1:{srv.server_address[1]}")
    mac = updater.check_github("me/modeler", current="0.1.0", ext="dmg", arch="arm64")
    assert mac["available"] and mac["latest"] == "0.3.0" and mac["url"] == "u3"
    linux = updater.check_github("me/modeler", current="0.1.0", ext="appimage", arch="x86_64")
    assert linux["url"] == "u1"
    assert not updater.check_github("me/modeler", current="0.3.0", ext="dmg", arch="arm64")["available"]
    assert "no published release" in updater.check_github("me/other", ext="dmg")["error"]
    assert "owner/name" in updater.check_github("not a repo")["error"]
    srv.shutdown()


# ---------------------------------------------------------------------------- library
def test_trash_fallback_and_api_guard(tmp_path, monkeypatch):
    import shutil
    import sys

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    m = tmp_path / "models" / "tiny"
    m.mkdir(parents=True)
    (m / "config.json").write_text("{}")
    where = library.move_to_trash(str(m))
    assert not m.exists() and (tmp_path / "xdg/Trash/files/tiny/config.json").exists()
    assert (tmp_path / "xdg/Trash/info/tiny.trashinfo").read_text().startswith("[Trash Info]")
    assert where.endswith("tiny")


def test_library_api_only_trashes_library_models(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from modeler.server import create_app

    models = tmp_path / "models"
    (models / "a").mkdir(parents=True)
    (models / "a" / "model.gguf").write_bytes(b"x" * 100)
    s = Settings(tmp_path / "s.json")
    s.update({"download_dir": str(models)})
    trashed = []
    monkeypatch.setattr(library, "move_to_trash", lambda p: trashed.append(p) or "Trash")
    with TestClient(create_app(s, token="t")) as c:
        h = {"x-modeler-token": "t"}
        disk = c.get("/api/library/disk", headers=h).json()
        assert disk["count"] == 1 and disk["models_bytes"] == 100 and disk["drives"][0]["free"] > 0
        assert c.post("/api/library/trash", json={"path": str(tmp_path)}, headers=h).status_code == 422
        assert c.post("/api/library/trash", json={"path": str(models / "a")}, headers=h).status_code == 200
    assert trashed == [str(models / "a")]


# ---------------------------------------------------------------------------- keychain
def test_secrets_move_into_keyring(tmp_path, monkeypatch):
    import keyring
    from keyring.backend import KeyringBackend

    class Mem(KeyringBackend):
        priority = 1
        store = {}

        def get_password(self, service, user):
            return self.store.get((service, user))

        def set_password(self, service, user, pw):
            self.store[(service, user)] = pw

        def delete_password(self, service, user):
            self.store.pop((service, user), None)

    keyring.set_keyring(Mem())
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"hf_token": "hf_old_secret", "download_dir": "/x"}))
    monkeypatch.setenv("MODELER_SECRET_STORE", "keyring")
    s = Settings(path)
    assert s.get("hf_token") == "hf_old_secret"
    assert "hf_old_secret" not in path.read_text()  # migrated out of the file
    s.update({"runpod_api_key": "rp_new"})
    assert Mem.store[("Modeler", "runpod_api_key")] == "rp_new" and "rp_new" not in path.read_text()
    assert Settings(path).get("runpod_api_key") == "rp_new"
    assert s.public()["secret_store"] == "keyring" and s.public()["runpod_api_key"]["set"]
    s.update({"runpod_api_key": ""})
    assert ("Modeler", "runpod_api_key") not in Mem.store
