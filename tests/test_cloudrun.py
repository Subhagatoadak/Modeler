"""RunPod batch jobs (GPU quantization / distillation). RunPod is mocked: the pod is the real pod-side
server (serve.py from the bundle) running locally, reached through RUNPOD_PROXY_TEMPLATE."""
import base64
import hashlib
import io
import os
import socket
import subprocess
import sys
import tarfile
import time

import pytest

from modeler import cloudrun, runpod
from modeler.config import Settings
from modeler.deploy import EndpointRegistry
from modeler.downloader import DownloadManager
from modeler.jobs import JobRunner


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def unpack(b64: str, dest) -> dict:
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")
        return {m.name: m for m in tar.getmembers()}


class FakePod:
    """Pretends to be RunPod: 'boots' the bundle in a temp dir and serves it with the bundled serve.py."""

    def __init__(self, tmp_path, monkeypatch, exit_code=0, weights=b"w" * 300_000):
        self.tmp, self.exit_code, self.weights = tmp_path, exit_code, weights
        self.created, self.terminated, self.procs = [], [], []
        self.port = free_port()
        monkeypatch.setenv("RUNPOD_PROXY_TEMPLATE", f"http://127.0.0.1:{self.port}")
        monkeypatch.setattr(runpod, "create_pod", self.create)
        monkeypatch.setattr(runpod, "terminate_pod", lambda key, pod_id: self.terminated.append(pod_id))
        monkeypatch.setattr(cloudrun, "POLL", 0.05)

    def create(self, api_key, **kw):
        self.created.append(kw)
        env = kw["env"]
        work = self.tmp / "pod"
        self.members = unpack(env["MODELER_BUNDLE"], work)
        result = work / "out" / os.path.basename(env["MODELER_RESULT"])
        (work / "out").mkdir(exist_ok=True)
        (work / "out" / "job.log").write_text("loading model\ncalibrating 100%\n")
        penv = {**os.environ, "MODELER_TOKEN": env["MODELER_TOKEN"], "MODELER_RESULT": str(result),
                "MODELER_PORT": str(self.port)}
        if self.exit_code == 0:
            (result / "sub").mkdir(parents=True)
            (result / "model.safetensors").write_bytes(self.weights)
            (result / "sub" / "config.json").write_text('{"quant": "awq"}')
            subprocess.run([sys.executable, "serve.py", "manifest"], cwd=work, env=penv, check=True)
        (work / "exit_code").write_text(str(self.exit_code))
        self.procs.append(subprocess.Popen([sys.executable, "serve.py"], cwd=work, env=penv))
        return {"id": "jobpod1"}

    def close(self):
        for p in self.procs:
            p.kill()
            p.wait()


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    settings = Settings()
    settings.update({"runpod_api_key": "k", "hf_token": "hf_x", "monthly_budget": 0.0, "parallel_connections": 2})
    jobs = JobRunner()
    reg = EndpointRegistry(jobs, tmp_path / "endpoints.json")
    dl = DownloadManager(settings, state_path=tmp_path / "downloads.json", retry_cap=0.2)
    dl.start()
    runner = cloudrun.CloudRunner(reg, jobs, dl, settings)
    yield runner
    dl.shutdown()


def wait_job(runner, job, timeout=20):
    end = time.time() + timeout
    while job.status == "running" and time.time() < end:
        time.sleep(0.05)
    return job


def test_quantize_spec_only_gpu_methods_and_hub_repos():
    spec = cloudrun.quantize_spec("awq", "Qwen/Qwen2.5-7B-Instruct", {"calibration_samples": 128})
    assert spec["result"] == "/workspace/job/out/Qwen2.5-7B-Instruct-awq"
    assert "out/quantize_awq.sh" in spec["files"] and "out/quantize_awq.py" in spec["files"]
    assert "Qwen/Qwen2.5-7B-Instruct" in spec["files"]["out/quantize_awq.py"]
    assert "bash /workspace/job/out/quantize_awq.sh" in spec["files"]["run.sh"]
    with pytest.raises(cloudrun.CloudRunError, match="runs on this machine"):
        cloudrun.quantize_spec("gguf", "Qwen/Qwen2.5-7B-Instruct")
    with pytest.raises(cloudrun.CloudRunError, match="repo id"):
        cloudrun.quantize_spec("gptq", "/Users/me/models/qwen")


def pipeline(**overrides):
    nodes = [{"id": "s", "type": "student", "params": {"model": "Qwen/Qwen2.5-0.5B-Instruct"}},
             {"id": "d", "type": "dataset", "params": {}},
             {"id": "t", "type": "trainer", "params": {}},
             {"id": "e", "type": "export", "params": {"output_dir": "my-student"}}]
    for n in nodes:
        n["params"].update(overrides.get(n["type"], {}))
    return {"nodes": nodes + overrides.get("extra", []),
            "edges": [{"from": "d", "to": "s"}, {"from": "s", "to": "t"}, {"from": "t", "to": "e"}]}


def test_distill_spec_and_rejections():
    spec = cloudrun.distill_spec(pipeline())
    assert spec["result"] == "/workspace/job/out/my-student"
    assert "out/distill.py" in spec["files"] and "bash /workspace/job/out/run_pipeline.sh" in spec["files"]["run.sh"]
    assert "cd /workspace/job/out" in spec["files"]["out/run_pipeline.sh"]
    with pytest.raises(cloudrun.CloudRunError, match="local file"):
        cloudrun.distill_spec(pipeline(dataset={"local_path": "~/data.jsonl"}))
    with pytest.raises(cloudrun.CloudRunError, match="local path"):
        cloudrun.distill_spec(pipeline(student={"model": "/Users/me/student"}))
    with pytest.raises(cloudrun.CloudRunError, match="quantize node"):
        cloudrun.distill_spec(pipeline(extra=[{"id": "q", "type": "quantize", "params": {}}]))
    teacher = {"id": "x", "type": "teacher", "params": {"source": "endpoint", "endpoint_url": "http://localhost:8080/v1"}}
    synth = {"id": "y", "type": "synth", "params": {}}
    with pytest.raises(cloudrun.CloudRunError, match="cannot reach"):
        cloudrun.distill_spec(pipeline(extra=[teacher, synth]))


def test_remote_quantize_streams_log_downloads_result_and_stops_pod(cloud, tmp_path, monkeypatch):
    pod = FakePod(tmp_path, monkeypatch)
    try:
        spec = cloudrun.quantize_spec("awq", "Qwen/Qwen2.5-7B-Instruct")
        job = cloud.launch(spec, gpu_type_id="NVIDIA A40", max_hours=2, price_hr=0.4, dest=str(tmp_path / "models"))
        wait_job(cloud, job)
        log = "\n".join(job.lines)
        assert job.status == "succeeded", log
        # pod request: stock image, bash bootstrap, bundle + secrets in env
        req = pod.created[0]
        assert req["image"] == cloudrun.JOB_IMAGE and req["entrypoint"] == ["bash", "-c"]
        assert req["env"]["HF_TOKEN"] == "hf_x" and "serve.py" in pod.members and "run.sh" in pod.members
        # job log from the pod arrived in the console
        assert "calibrating 100%" in log and "pod terminated (job finished)" in log
        out = tmp_path / "models" / "Qwen2.5-7B-Instruct-awq"
        assert (out / "model.safetensors").read_bytes() == pod.weights
        assert (out / "sub" / "config.json").read_text() == '{"quant": "awq"}'
        assert pod.terminated == ["jobpod1"]
        assert cloud.registry.job_pods() == []
        assert cloud.registry.list() == []  # job pods never show up as chat endpoints
    finally:
        pod.close()


def test_failed_remote_job_stops_pod_without_download(cloud, tmp_path, monkeypatch):
    pod = FakePod(tmp_path, monkeypatch, exit_code=3)
    try:
        job = cloud.launch(cloudrun.quantize_spec("fp8", "org/model"), gpu_type_id="NVIDIA H100 80GB HBM3",
                           max_hours=1, dest=str(tmp_path / "models"))
        wait_job(cloud, job)
        assert job.status == "failed" and job.returncode == 3
        assert pod.terminated == ["jobpod1"] and not (tmp_path / "models" / "model-fp8").exists()
    finally:
        pod.close()


def test_cancel_terminates_pod(cloud, tmp_path, monkeypatch):
    monkeypatch.setenv("RUNPOD_PROXY_TEMPLATE", f"http://127.0.0.1:{free_port()}")  # pod never comes up
    terminated = []
    monkeypatch.setattr(runpod, "create_pod", lambda key, **kw: {"id": "p9"})
    monkeypatch.setattr(runpod, "terminate_pod", lambda key, pod_id: terminated.append(pod_id))
    monkeypatch.setattr(cloudrun, "POLL", 0.05)
    job = cloud.launch(cloudrun.quantize_spec("gptq", "org/model"), gpu_type_id="NVIDIA A40", max_hours=1,
                       dest=str(tmp_path))
    cloud.jobs.cancel(job.id)
    wait_job(cloud, job)
    assert job.status == "cancelled" and terminated == ["p9"]


def test_job_pods_count_toward_budget_and_hit_time_limit(cloud, tmp_path, monkeypatch):
    monkeypatch.setenv("RUNPOD_PROXY_TEMPLATE", f"http://127.0.0.1:{free_port()}")
    terminated = []
    monkeypatch.setattr(runpod, "create_pod", lambda key, **kw: {"id": "p7"})
    monkeypatch.setattr(runpod, "terminate_pod", lambda key, pod_id: terminated.append(pod_id))
    job = cloud.launch(cloudrun.quantize_spec("gptq", "org/model"), gpu_type_id="NVIDIA A40", max_hours=1,
                       price_hr=2.0, dest=str(tmp_path))
    ep = cloud.registry.job_pods()[0]
    ep.created -= 1800
    assert cloud.registry.budget_status(100)["spent"] == pytest.approx(1.0, rel=0.02)
    from modeler.deploy import BudgetError
    with pytest.raises(BudgetError):
        cloud.registry.check_budget(1.5, 1.0)
    ep.created -= 3600  # now past its 1 h limit
    cloud.registry.tick(cloud.settings, time.time())
    assert terminated == ["p7"]
    wait_job(cloud, job)
    assert job.status == "failed"


def test_estimate_and_bundle_roundtrip(tmp_path):
    e = cloudrun.estimate("quantize", 7, "awq")
    assert 22 <= e["vram_gb"] <= 28 and e["hours"] < 1.5
    assert cloudrun.estimate("distill", 0.5)["vram_gb"] < 16
    names = unpack(cloudrun.bundle({"run.sh": "echo hi", "out/a.py": "x"}), tmp_path)
    assert names["run.sh"].mode == 0o755 and (tmp_path / "out" / "a.py").read_text() == "x"
    assert hashlib.sha256(b"").hexdigest()  # sanity: hashlib import used by manifest on the pod


def test_suggest_api_picks_big_enough_gpus(monkeypatch):
    from fastapi.testclient import TestClient

    from modeler import capacity, server
    sizes = {"org/big": 32.0, "org/teacher": 7.0, "org/student": 0.5}
    monkeypatch.setattr(server, "_resolve_spec", lambda state, m: capacity.ModelSpec(name="x", params_b=sizes[m["repo"]]))
    c = TestClient(server.create_app(token="t"), headers={"x-modeler-token": "t"})
    r = c.post("/api/cloudrun/suggest", json={"kind": "quantize", "method": "awq", "repo": "org/big"}).json()
    assert r["vram_gb"] > 80 and r["options"]
    assert all(o["vram_gb"] >= r["vram_gb"] for o in r["options"])
    assert [o["price_hr"] for o in r["options"]] == sorted(o["price_hr"] for o in r["options"])
    p = pipeline(student={"model": "org/student"}, extra=[
        {"id": "x", "type": "teacher", "params": {"model": "org/teacher"}}, {"id": "k", "type": "kd_loss", "params": {}},
        {"id": "l", "type": "lora", "params": {}}])
    r = c.post("/api/cloudrun/suggest", json={"kind": "distill", "pipeline": p}).json()
    assert 15 < r["vram_gb"] < 30 and all(o["count"] == 1 for o in r["options"])
    bad = c.post("/api/cloudrun/distill", json={"pipeline": pipeline(dataset={"local_path": "/x.jsonl"}), "gpu_id": "g"})
    assert bad.status_code == 422 and "local file" in bad.json()["detail"]
    bad = c.post("/api/cloudrun/quantize", json={"method": "gguf", "repo": "org/big", "gpu_id": "g"})
    assert bad.status_code == 422
