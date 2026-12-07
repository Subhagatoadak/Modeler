"""Horizontal scale-out: replica capacity, the users→replicas curve and load-balanced replica groups.

RunPod is mocked throughout - no real cloud calls.
"""
import pytest

from modeler import capacity, runpod
from modeler.capacity import UsageProfile, plan, spec_from_config
from modeler.deploy import EndpointRegistry
from modeler.jobs import JobRunner

from test_planning import LLAMA8B


def _spec():
    return spec_from_config(LLAMA8B, params=8.03e9)


def test_replica_capacity_respects_memory_and_speed():
    spec, usage = _spec(), UsageProfile(concurrent_users=1, target_tokens_per_sec=15, context_tokens=4096)
    gpu = capacity.lookup_gpu("NVIDIA A40")
    usable = gpu.vram_gb * 0.9
    mem_cap = capacity._max_users_in_memory(spec, usage, "bf16", usable)
    cap = capacity.replica_capacity(spec, usage, "bf16", usable, gpu.bandwidth_gbs, gpu.tflops)
    assert 1 <= cap <= mem_cap
    # a stricter per-user speed target can only lower what one replica holds
    strict = UsageProfile(concurrent_users=1, target_tokens_per_sec=22, context_tokens=4096)
    assert capacity.replica_capacity(spec, strict, "bf16", usable, gpu.bandwidth_gbs, gpu.tflops) <= cap


def test_many_users_scale_out_to_replicas():
    p = plan(_spec(), UsageProfile(concurrent_users=1000, target_tokens_per_sec=25), {"kind": "cpu"})
    best = p["picks"]["best_value"]
    assert best["meets_target"] and best["replicas"] > 1
    assert best["replicas"] * best["max_users_per_replica"] >= 1000
    assert best["total_gpus"] == best["replicas"] * best["gpus_per_replica"]
    sc = p["scaling"]
    assert sc["option"]["gpu_id"] == best["gpu_id"]
    assert any(r["current"] and r["users"] == 1000 for r in sc["curve"])


def test_scaling_curve_is_monotonic():
    p = plan(_spec(), UsageProfile(concurrent_users=40, target_tokens_per_sec=25), {"kind": "cpu"})
    curve = p["scaling"]["curve"]
    assert [r["users"] for r in curve] == sorted(r["users"] for r in curve)
    for a, b in zip(curve, curve[1:]):
        assert b["replicas"] >= a["replicas"] and b["monthly_cost"] >= a["monthly_cost"]
    opt = p["scaling"]["option"]
    for r in curve:
        assert r["replicas"] == -(-r["users"] // opt["max_users_per_replica"])


@pytest.fixture
def registry(tmp_path, monkeypatch):
    created, terminated = [], []

    def fake_create(api_key, *, name, **kw):
        created.append(name)
        if len(created) > fake_create.limit:
            raise runpod.RunPodError("no capacity")
        return {"id": f"pod{len(created)}"}

    fake_create.limit = 99
    monkeypatch.setattr(runpod, "create_vllm_pod", fake_create)
    monkeypatch.setattr(runpod, "terminate_pod", lambda key, pod_id: terminated.append(pod_id))
    monkeypatch.setattr(EndpointRegistry, "_watch", lambda self, ep: None)
    reg = EndpointRegistry(JobRunner(), tmp_path / "endpoints.json")
    return reg, created, terminated, fake_create


def _launch(reg, replicas, price=3.0):
    return reg.launch_runpod("k", model="org/m", gpu_type_id="NVIDIA A40", gpu_count=1, max_model_len=4096,
                             hf_token="", cloud_type="SECURE", quantization=None, price_hr=price, replicas=replicas)


def test_group_routes_round_robin_over_ready_members(registry):
    reg, created, _, _ = registry
    g = _launch(reg, 3)
    assert g.kind == "group" and len(g.members) == 3 and created == ["modeler-m-1", "modeler-m-2", "modeler-m-3"]
    listed = reg.list()
    assert [e["id"] for e in listed] == [g.id]  # members are nested, not listed separately
    assert len(listed[0]["replicas"]) == 3 and listed[0]["price_hr"] == 3.0
    with pytest.raises(RuntimeError):
        reg.route(g.id)  # nothing ready yet
    m = [reg.endpoints[i] for i in g.members]
    m[0].status = m[2].status = "ready"
    picks = [reg.route(g.id).id for _ in range(4)]
    assert picks == [m[0].id, m[2].id, m[0].id, m[2].id]
    assert reg.list()[0]["status"] == "ready"


def test_single_replica_is_a_plain_pod(registry):
    reg, *_ = registry
    ep = _launch(reg, 1)
    assert ep.kind == "runpod" and reg.route(ep.id) is ep


def test_stop_group_terminates_every_pod(registry):
    reg, _, terminated, _ = registry
    g = _launch(reg, 2)
    reg.stop(g.id, "k")
    assert sorted(terminated) == ["pod1", "pod2"] and reg.endpoints == {}


def test_partial_launch_failure_cleans_up(registry):
    reg, _, terminated, fake_create = registry
    fake_create.limit = 2
    with pytest.raises(runpod.RunPodError):
        _launch(reg, 4)
    assert sorted(terminated) == ["pod1", "pod2"] and reg.endpoints == {}
