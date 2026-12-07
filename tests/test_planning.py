import json
import struct

from modeler import capacity
from modeler.capacity import ModelSpec, UsageProfile, plan, spec_from_config, spec_from_local

LLAMA8B = {
    "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
    "intermediate_size": 14336, "vocab_size": 128256, "max_position_embeddings": 131072, "hidden_act": "silu",
    "torch_dtype": "bfloat16",
}
APPLE_8GB = {"kind": "apple", "accelerator": {"name": "M2", "usable_gb": 5.8, "bandwidth_gbs": 100, "tflops": 3.6}}


def test_param_estimate_matches_llama3_8b():
    spec = spec_from_config(LLAMA8B)
    assert 7.8 < spec.params_b < 8.3
    assert spec.kv_bytes_per_token() == 2 * 32 * 8 * 128 * 2


def test_moe_active_params():
    cfg = dict(LLAMA8B, num_local_experts=8, num_experts_per_tok=2)
    spec = spec_from_config(cfg)
    assert spec.is_moe and spec.active_params_b < spec.params_b / 2


def test_plan_picks_and_local_fit():
    spec = spec_from_config(LLAMA8B, params=8.03e9)
    p = plan(spec, UsageProfile(concurrent_users=8, target_tokens_per_sec=25), APPLE_8GB)
    best = p["picks"]["best_value"]
    assert best["meets_target"] and best["price_hr"] > 0
    assert p["picks"]["best_quality"]["precision"] == "bf16"
    assert p["options"] == sorted(p["options"], key=lambda o: (not o["meets_target"], o["price_hr"]))
    local = p["local"]
    assert not next(r for r in local["rows"] if r["precision"] == "bf16")["fits"]
    assert local["recommended"] and local["recommended"]["fits"]


def test_huge_context_needs_more_gpus():
    spec = spec_from_config(LLAMA8B, params=8.03e9)
    small = plan(spec, UsageProfile(concurrent_users=1, context_tokens=4096, precision="bf16"))
    big = plan(spec, UsageProfile(concurrent_users=64, context_tokens=32768, precision="bf16"))
    assert big["memory"]["total_gb"] > 4 * small["memory"]["total_gb"]


def test_training_plan():
    spec = spec_from_config(LLAMA8B, params=8.03e9)
    full = plan(spec, UsageProfile(workload="full_finetune"))
    lora = plan(spec, UsageProfile(workload="qlora"))
    assert full["memory"]["total_gb"] > 5 * lora["memory"]["total_gb"]
    assert lora["picks"]["best_value"]["job_cost"] > 0


def test_usage_from_dict_coerces():
    u = UsageProfile.from_dict({"concurrent_users": "4", "budget_per_month": 300, "bogus": 1, "context_tokens": ""})
    assert u.concurrent_users == 4 and u.budget_per_month == 300 and u.context_tokens == 4096


def _write_gguf(path):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = [("general.architecture", 8, s("llama")), ("llama.block_count", 4, struct.pack("<I", 2)),
          ("llama.embedding_length", 4, struct.pack("<I", 64)), ("llama.attention.head_count", 4, struct.pack("<I", 4)),
          ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + s("a") + s("b"))]
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 2, len(kv))
    for k, t, v in kv:
        out += s(k) + struct.pack("<I", t) + v
    for name, dims in (("w1", (64, 64)), ("w2", (64, 10))):
        out += s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", 0, 0)
    path.write_bytes(out)


def test_gguf_and_safetensors_readers(tmp_path):
    g = tmp_path / "m.gguf"
    _write_gguf(g)
    spec = spec_from_local(g)
    assert spec.layers == 2 and spec.hidden == 64 and spec.params_b == round(64 * 74 / 1e9, 3)

    d = tmp_path / "hf"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(LLAMA8B))
    header = json.dumps({"a": {"dtype": "BF16", "shape": [1000, 1000], "data_offsets": [0, 0]}}).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    spec = spec_from_local(d)
    assert spec.params_b == 0.001 and spec.source.endswith("exact params")


def test_lookup_gpu():
    assert capacity.lookup_gpu("NVIDIA GeForce RTX 4090").name == "RTX 4090"
    assert capacity.lookup_gpu("NVIDIA H100 80GB HBM3").name.startswith("H100")
