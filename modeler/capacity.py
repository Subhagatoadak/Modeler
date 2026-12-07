"""Capacity planning: memory sizing, throughput estimates and GPU (RunPod) recommendations.

All numbers are first-order estimates (memory-bandwidth-bound decoding, compute-bound
prefill/training).  They are meant for choosing hardware, not for SLAs.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import app_dir

# bytes per parameter for each precision / quant format
BYTES_PER_PARAM = {
    "fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0,
    "q8_0": 1.0625, "q6_k": 0.82, "q5_k_m": 0.71, "q4_k_m": 0.606, "int4": 0.53,
    "q3_k_m": 0.49, "q2_k": 0.37,
}
PRECISION_LABEL = {
    "fp32": "FP32", "bf16": "BF16", "fp16": "FP16", "fp8": "FP8", "int8": "INT8",
    "q8_0": "Q8_0 / 8-bit", "q6_k": "Q6_K / 6-bit", "q5_k_m": "Q5_K_M / 5-bit", "q4_k_m": "Q4_K_M / 4-bit",
    "int4": "INT4 (AWQ/GPTQ)", "q3_k_m": "Q3_K_M / 3-bit", "q2_k": "Q2_K / 2-bit", "native": "As stored",
}
# rough share of full-precision quality retained
QUALITY = {
    "fp32": 100, "bf16": 100, "fp16": 100, "fp8": 99.5, "int8": 99, "q8_0": 99.5, "q6_k": 99,
    "q5_k_m": 98, "q4_k_m": 96, "int4": 96, "q3_k_m": 91, "q2_k": 80, "native": 100,
}
LOCAL_PRECISIONS = ["bf16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]


@dataclass
class GPU:
    id: str  # RunPod gpuTypeId
    name: str
    vram_gb: float
    bandwidth_gbs: float
    tflops: float  # dense BF16 tensor TFLOPS
    fp8: bool
    price_hr: float  # approx. secure-cloud on-demand $/hr
    community_price_hr: float | None = None


DEFAULT_GPUS = [
    GPU("NVIDIA RTX A4000", "RTX A4000", 16, 448, 77, False, 0.25, 0.17),
    GPU("NVIDIA RTX A5000", "RTX A5000", 24, 768, 111, False, 0.27, 0.16),
    GPU("NVIDIA GeForce RTX 3090", "RTX 3090", 24, 936, 71, False, 0.43, 0.22),
    GPU("NVIDIA L4", "L4", 24, 300, 121, True, 0.43, None),
    GPU("NVIDIA GeForce RTX 4090", "RTX 4090", 24, 1008, 165, True, 0.69, 0.34),
    GPU("NVIDIA GeForce RTX 5090", "RTX 5090", 32, 1792, 209, True, 0.94, 0.69),
    GPU("NVIDIA A40", "A40", 48, 696, 150, False, 0.40, 0.35),
    GPU("NVIDIA RTX A6000", "RTX A6000", 48, 768, 155, False, 0.49, 0.33),
    GPU("NVIDIA RTX 6000 Ada Generation", "RTX 6000 Ada", 48, 960, 364, True, 0.77, 0.74),
    GPU("NVIDIA L40S", "L40S", 48, 864, 362, True, 0.86, 0.79),
    GPU("NVIDIA A100 80GB PCIe", "A100 PCIe 80GB", 80, 1935, 312, False, 1.64, 1.19),
    GPU("NVIDIA A100-SXM4-80GB", "A100 SXM 80GB", 80, 2039, 312, False, 1.74, 1.39),
    GPU("NVIDIA H100 PCIe", "H100 PCIe", 80, 2000, 756, True, 2.39, 1.99),
    GPU("NVIDIA H100 80GB HBM3", "H100 SXM", 80, 3350, 989, True, 2.69, 2.69),
    GPU("NVIDIA H200", "H200", 141, 4800, 989, True, 3.59, None),
    GPU("NVIDIA B200", "B200", 180, 8000, 2250, True, 5.99, None),
]


def _prices_path() -> Path:
    return app_dir() / "gpu_prices.json"


def load_gpus() -> list[GPU]:
    gpus = [GPU(**asdict(g)) for g in DEFAULT_GPUS]
    try:
        overrides = json.loads(_prices_path().read_text())
    except (OSError, ValueError):
        overrides = {}
    for g in gpus:
        o = overrides.get(g.id)
        if o:
            g.price_hr = o.get("price_hr") or g.price_hr
            g.community_price_hr = o.get("community_price_hr", g.community_price_hr)
    return gpus


def save_price_overrides(rows: list[dict]) -> int:
    known = {g.id for g in DEFAULT_GPUS}
    data = {}
    for r in rows:
        if r.get("id") in known and (r.get("securePrice") or r.get("communityPrice")):
            data[r["id"]] = {
                "price_hr": r.get("securePrice") or r.get("communityPrice"),
                "community_price_hr": r.get("communityPrice"),
            }
    _prices_path().write_text(json.dumps(data, indent=1))
    return len(data)


def lookup_gpu(name: str) -> GPU | None:
    n = name.lower().replace("nvidia", "").replace("geforce", "").strip()

    def has(hay: str, needle: str) -> bool:  # whole-token match, so "a40" never matches "a4000"
        return bool(needle) and re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", hay) is not None

    for g in DEFAULT_GPUS:  # exact name or RunPod id wins outright
        if n in (g.name.lower(), g.id.lower().replace("nvidia", "").replace("geforce", "").strip()):
            return g
    best = None
    for g in DEFAULT_GPUS:
        key = g.name.lower()
        gid = g.id.lower().replace("nvidia", "").replace("geforce", "").strip()
        if has(n, key) or has(key, n) or has(n, gid):
            if best is None or len(g.name) > len(best.name):
                best = g
    return best


# --------------------------------------------------------------------------- model spec
@dataclass
class ModelSpec:
    name: str = "model"
    params_b: float = 7.0
    active_params_b: float | None = None
    layers: int = 32
    hidden: int = 4096
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    vocab: int = 32000
    max_context: int = 8192
    native_dtype: str = "bf16"
    disk_bytes: int | None = None
    is_moe: bool = False
    source: str = "estimate"
    notes: list[str] = field(default_factory=list)

    @property
    def active_b(self) -> float:
        return self.active_params_b or self.params_b

    def kv_bytes_per_token(self, kv_bytes: float = 2.0) -> float:
        return 2 * self.layers * self.kv_heads * self.head_dim * kv_bytes


def _text_config(cfg: dict) -> dict:
    for key in ("text_config", "llm_config", "language_config"):
        sub = cfg.get(key)
        if isinstance(sub, dict) and sub.get("hidden_size"):
            merged = dict(cfg)
            merged.update(sub)
            return merged
    return cfg


def estimate_params(cfg: dict) -> tuple[float, float]:
    """(total, active) parameter count from a transformers config.json."""
    c = _text_config(cfg)
    h = c.get("hidden_size") or c.get("n_embd") or c.get("d_model") or 4096
    L = c.get("num_hidden_layers") or c.get("n_layer") or c.get("num_layers") or 32
    heads = c.get("num_attention_heads") or c.get("n_head") or 32
    kv = c.get("num_key_value_heads") or heads
    hd = c.get("head_dim") or h // heads
    ffn = c.get("intermediate_size") or c.get("ffn_dim") or 4 * h
    moe_ffn = c.get("moe_intermediate_size") or ffn
    V = c.get("vocab_size") or 32000
    gated = str(c.get("hidden_act", c.get("hidden_activation", "silu"))).lower() in ("silu", "swiglu", "gelu_pytorch_tanh", "geglu")
    mats = 3 if gated else 2
    attn = h * heads * hd * 2 + h * kv * hd * 2
    experts = c.get("num_local_experts") or c.get("num_experts") or c.get("n_routed_experts") or 0
    topk = c.get("num_experts_per_tok") or c.get("moe_topk") or 2
    shared = c.get("n_shared_experts") or 0
    if experts:
        mlp_total = mats * h * moe_ffn * (experts + shared)
        mlp_active = mats * h * moe_ffn * (topk + shared)
    else:
        mlp_total = mlp_active = mats * h * ffn
    emb = V * h * (1 if c.get("tie_word_embeddings") else 2)
    return L * (attn + mlp_total) + emb, L * (attn + mlp_active) + emb


def spec_from_config(cfg: dict, name: str = "model", params: float | None = None) -> ModelSpec:
    c = _text_config(cfg)
    heads = c.get("num_attention_heads") or c.get("n_head") or 32
    h = c.get("hidden_size") or c.get("n_embd") or c.get("d_model") or 4096
    total, active = estimate_params(cfg)
    experts = c.get("num_local_experts") or c.get("num_experts") or c.get("n_routed_experts") or 0
    dtype = str(c.get("torch_dtype") or c.get("dtype") or "bfloat16")
    spec = ModelSpec(
        name=name,
        params_b=round((params or total) / 1e9, 3),
        active_params_b=round(active / 1e9, 3) if experts else None,
        layers=c.get("num_hidden_layers") or c.get("n_layer") or c.get("num_layers") or 32,
        hidden=h,
        heads=heads,
        kv_heads=c.get("num_key_value_heads") or heads,
        head_dim=c.get("head_dim") or h // heads,
        vocab=c.get("vocab_size") or 32000,
        max_context=c.get("max_position_embeddings") or c.get("n_positions") or c.get("seq_length") or 4096,
        native_dtype={"float32": "fp32", "float16": "fp16"}.get(dtype, "bf16"),
        is_moe=bool(experts),
        source="config.json" + (" + exact params" if params else " (params estimated)"),
    )
    if experts and params:
        spec.active_params_b = round(params / 1e9 * active / max(total, 1), 3)
    if c.get("quantization") or c.get("quantization_config"):
        spec.notes.append("Checkpoint is already quantized; 'As stored' precision uses its on-disk size.")
    return spec


# --------------------------------------------------------------------------- file readers
def safetensors_params(path: Path) -> tuple[int, set[str]]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n > 200_000_000:
            raise ValueError("header too large")
        header = json.loads(fh.read(n))
    total, dtypes = 0, set()
    for key, v in header.items():
        if key == "__metadata__":
            continue
        total += math.prod(v["shape"]) if v["shape"] else 1
        dtypes.add(v["dtype"])
    return total, dtypes


_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf_meta(path: Path) -> dict:
    """Read GGUF metadata (skipping big arrays) and count tensor parameters."""
    with open(path, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = struct.unpack("<I", fh.read(4))[0]
        n_tensors, n_kv = struct.unpack("<QQ", fh.read(16))

        def rstr() -> str:
            (ln,) = struct.unpack("<Q", fh.read(8))
            return fh.read(ln).decode("utf-8", "replace")

        def rval(t: int):
            if t in _GGUF_SCALARS:
                fmt = _GGUF_SCALARS[t]
                return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))[0]
            if t == 8:
                return rstr()
            if t == 9:
                at, cnt = struct.unpack("<IQ", fh.read(12))
                if at in _GGUF_SCALARS:
                    fh.seek(struct.calcsize(_GGUF_SCALARS[at]) * cnt, 1)
                else:
                    for _ in range(cnt):
                        rval(at)
                return f"<array {cnt}>"
            raise ValueError(f"unknown gguf type {t}")

        meta = {"version": version}
        for _ in range(n_kv):
            key = rstr()
            (t,) = struct.unpack("<I", fh.read(4))
            meta[key] = rval(t)
        params = 0
        for _ in range(n_tensors):
            rstr()
            (nd,) = struct.unpack("<I", fh.read(4))
            dims = struct.unpack(f"<{nd}Q", fh.read(8 * nd))
            fh.read(4 + 8)  # type + offset
            params += math.prod(dims)
        meta["_params"] = params
    return meta


def spec_from_gguf(path: Path) -> ModelSpec:
    meta = read_gguf_meta(path)
    arch = meta.get("general.architecture", "llama")
    g = lambda k, d=None: meta.get(f"{arch}.{k}", d)  # noqa: E731
    heads = g("attention.head_count", 32) or 32
    hidden = g("embedding_length", 4096)
    files = sorted(path.parent.glob(path.name.split("-00001-of-")[0] + "*.gguf")) if "-00001-of-" in path.name else [path]
    params = meta["_params"]
    experts = g("expert_count", 0)
    return ModelSpec(
        name=meta.get("general.name") or path.stem,
        params_b=round(params / 1e9, 3),
        active_params_b=None,
        layers=g("block_count", 32),
        hidden=hidden,
        heads=heads,
        kv_heads=g("attention.head_count_kv", heads) or heads,
        head_dim=g("attention.key_length", hidden // heads) or hidden // heads,
        max_context=g("context_length", 4096),
        native_dtype="native",
        disk_bytes=sum(f.stat().st_size for f in files),
        is_moe=bool(experts),
        source="GGUF metadata",
    )


def spec_from_local(path: str | Path) -> ModelSpec:
    p = Path(path).expanduser()
    if p.is_file() and p.suffix == ".gguf":
        return spec_from_gguf(p)
    if not p.is_dir():
        raise FileNotFoundError(str(p))
    cfg_path = p / "config.json"
    ggufs = sorted(p.glob("*.gguf"))
    if not cfg_path.exists() and ggufs:
        return spec_from_gguf(ggufs[0])
    if not cfg_path.exists():
        raise ValueError("no config.json or .gguf file found in this folder")
    cfg = json.loads(cfg_path.read_text())
    weights = list(p.glob("*.safetensors"))
    params, dtypes, disk = 0, set(), 0
    for w in weights:
        try:
            n, d = safetensors_params(w)
            params += n
            dtypes |= d
        except (OSError, ValueError, KeyError):
            pass
        disk += w.stat().st_size
    if not weights:
        bins = list(p.glob("*.bin")) + list(p.glob("*.pt"))
        disk = sum(b.stat().st_size for b in bins)
    packed = bool(dtypes & {"U32", "U8", "I32", "U16"}) or bool(cfg.get("quantization") or cfg.get("quantization_config"))
    spec = spec_from_config(cfg, name=p.name, params=None if packed or not params else params)
    spec.disk_bytes = disk or None
    if packed:
        spec.native_dtype = "native"
    return spec


# --------------------------------------------------------------------------- planning
@dataclass
class UsageProfile:
    use_case: str = "chat"  # chat | rag | code | agents | batch | finetune
    workload: str = "inference"  # inference | lora | qlora | full_finetune
    concurrent_users: int = 1
    context_tokens: int = 4096  # max context reserved per request
    prompt_tokens: int = 1024
    output_tokens: int = 512
    target_tokens_per_sec: float = 20.0  # per user
    requests_per_day: int = 500
    precision: str = "auto"
    hours_per_day: float = 8.0
    budget_per_month: float | None = None
    cloud: str = "secure"  # secure | community
    train_seq_len: int = 2048
    train_batch_size: int = 4
    train_tokens_m: float = 10.0  # millions of tokens processed (dataset x epochs)

    @classmethod
    def from_dict(cls, d: dict) -> "UsageProfile":
        out = cls()
        for k, v in (d or {}).items():
            if k in cls.__dataclass_fields__ and v not in (None, ""):
                cur = getattr(out, k)
                try:
                    setattr(out, k, type(cur)(v) if cur is not None else float(v))
                except (TypeError, ValueError):
                    pass
        out.concurrent_users = max(1, out.concurrent_users)
        return out


def weights_bytes(spec: ModelSpec, precision: str) -> float:
    if precision in ("native", "auto") and spec.disk_bytes:
        return float(spec.disk_bytes)
    bpp = BYTES_PER_PARAM.get(precision, BYTES_PER_PARAM.get(spec.native_dtype, 2.0))
    return spec.params_b * 1e9 * bpp


def inference_memory(spec: ModelSpec, usage: UsageProfile, precision: str, users: int | None = None) -> dict:
    w = weights_bytes(spec, precision)
    users = users or usage.concurrent_users
    ctx = min(usage.context_tokens, spec.max_context or usage.context_tokens)
    kv = spec.kv_bytes_per_token() * ctx * users
    overhead = 0.6e9 + 0.03 * w + 0.05 * kv
    return {
        "precision": precision,
        "weights_gb": w / 1e9,
        "kv_cache_gb": kv / 1e9,
        "overhead_gb": overhead / 1e9,
        "total_gb": (w + kv + overhead) / 1e9,
        "kv_per_token_kb": spec.kv_bytes_per_token() / 1024,
        "context": ctx,
        "users": users,
    }


def training_memory(spec: ModelSpec, usage: UsageProfile) -> dict:
    P = spec.params_b * 1e9
    B, S = usage.train_batch_size, usage.train_seq_len
    act = B * S * spec.hidden * (2 * spec.layers + 40)
    if usage.workload == "full_finetune":
        w, opt, note = P * 2, P * 14, "BF16 weights + FP32 master/grad/Adam states (16 B/param)"
    elif usage.workload == "qlora":
        w, opt, note = P * 0.56, P * 0.01 * 16, "4-bit NF4 base + ~1% trainable LoRA params"
    else:
        w, opt, note = P * 2, P * 0.01 * 16, "BF16 frozen base + ~1% trainable LoRA params"
    overhead = 1.0e9 + 0.05 * w
    return {
        "precision": usage.workload,
        "weights_gb": w / 1e9,
        "optimizer_gb": opt / 1e9,
        "activations_gb": act / 1e9,
        "overhead_gb": overhead / 1e9,
        "total_gb": (w + opt + act + overhead) / 1e9,
        "note": note,
    }


def _decode_perf(spec: ModelSpec, usage: UsageProfile, precision: str, bandwidth_gbs: float, tflops: float, users: int) -> dict:
    w = weights_bytes(spec, precision)
    ratio = spec.active_b / spec.params_b if spec.params_b else 1
    w_read = w * min(1.0, ratio * (1 + 0.35 * (users - 1))) if spec.is_moe else w
    avg_ctx = usage.prompt_tokens + usage.output_tokens / 2
    kv_read = spec.kv_bytes_per_token() * avg_ctx
    step = (w_read + users * kv_read) / (bandwidth_gbs * 1e9 * 0.6)
    flops_tok = 2 * spec.active_b * 1e9
    compute_cap = tflops * 1e12 * 0.45 / flops_tok
    aggregate = min(users / step, compute_cap)
    ttft = usage.prompt_tokens * flops_tok / (tflops * 1e12 * 0.45) + step
    return {"per_user_tps": aggregate / users, "aggregate_tps": aggregate, "ttft_s": ttft}


def _gpu_option(spec: ModelSpec, usage: UsageProfile, gpu: GPU, n: int, precision: str, cal: float = 1.0) -> dict | None:
    price = gpu.community_price_hr if usage.cloud == "community" and gpu.community_price_hr else gpu.price_hr
    usable = n * (gpu.vram_gb * 0.92 - 1.0)
    eff = (1.0 if n == 1 else 0.85 ** math.log2(n)) * cal  # cal: measured/predicted speed from load tests
    bw, tf = gpu.bandwidth_gbs * n * eff, gpu.tflops * n * eff
    base = {"gpu": gpu.name, "gpu_id": gpu.id, "count": n, "vram_gb": gpu.vram_gb * n, "precision": precision,
            "calibrated": cal != 1.0}

    if usage.workload != "inference":
        mem = training_memory(spec, usage)
        if mem["total_gb"] > usable:
            return None
        factor = 6 if usage.workload == "full_finetune" else 4
        slow = 0.7 if usage.workload == "qlora" else 1.0
        tps = tf * 1e12 * 0.35 * slow / (factor * spec.active_b * 1e9)
        hours = usage.train_tokens_m * 1e6 / tps / 3600
        cost_hr = price * n
        return {
            **base, "precision": usage.workload, "need_gb": mem["total_gb"], "fits": True, "meets_target": True,
            "train_tokens_per_sec": tps, "train_hours": hours, "price_hr": cost_hr,
            "job_cost": cost_hr * hours, "monthly_cost": None, "replicas": 1,
            "headroom_pct": 100 * (1 - mem["total_gb"] / usable),
        }

    if inference_memory(spec, usage, precision, users=1)["total_gb"] > usable:
        return None
    # Horizontal scaling: how many concurrent users can ONE replica (pod) serve at the target speed?
    cap = replica_capacity(spec, usage, precision, usable, bw, tf)
    users = usage.concurrent_users
    meets = cap > 0
    replicas = math.ceil(users / cap) if meets else 1
    per_replica = math.ceil(users / replicas)
    if not meets:  # even one user is too slow here: report the single-replica numbers
        per_replica = min(users, max(1, _max_users_in_memory(spec, usage, precision, usable)))
    perf = _decode_perf(spec, usage, precision, bw, tf, per_replica)
    # request volume can also force extra replicas (throughput over the day)
    daily_capacity = perf["aggregate_tps"] * 86400 * 0.5
    needed = usage.requests_per_day * usage.output_tokens
    volume_replicas = max(1, math.ceil(needed / daily_capacity)) if daily_capacity else 1
    replicas = max(replicas, volume_replicas)
    mem = inference_memory(spec, usage, precision, users=per_replica)
    cost_hr = price * n * replicas
    return {
        **base, "need_gb": mem["total_gb"], "fits": True,
        "per_user_tps": perf["per_user_tps"], "aggregate_tps": perf["aggregate_tps"] * replicas, "ttft_s": perf["ttft_s"],
        "meets_target": meets, "replicas": replicas, "users_per_replica": per_replica,
        "max_users_per_replica": cap, "gpus_per_replica": n, "total_gpus": n * replicas,
        "price_hr": cost_hr, "replica_price_hr": price * n, "monthly_cost": cost_hr * usage.hours_per_day * 30,
        "headroom_pct": 100 * (1 - mem["total_gb"] / usable), "quality": QUALITY.get(precision, 100),
        "strategy": ("scale out" if replicas > 1 else "single pod") + (f" · {n}-GPU tensor parallel" if n > 1 else ""),
    }


def _max_users_in_memory(spec: ModelSpec, usage: UsageProfile, precision: str, usable_gb: float, limit: int = 4096) -> int:
    lo, hi = 0, limit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if inference_memory(spec, usage, precision, users=mid)["total_gb"] <= usable_gb:
            lo = mid
        else:
            hi = mid - 1
    return lo


def replica_capacity(spec: ModelSpec, usage: UsageProfile, precision: str, usable_gb: float, bw: float, tf: float) -> int:
    """Largest number of concurrent users one replica holds in memory while keeping the per-user speed target."""
    hi = _max_users_in_memory(spec, usage, precision, usable_gb)
    lo = 0
    while lo < hi:  # per-user speed only falls as users grow -> binary search
        mid = (lo + hi + 1) // 2
        if _decode_perf(spec, usage, precision, bw, tf, mid)["per_user_tps"] >= usage.target_tokens_per_sec:
            lo = mid
        else:
            hi = mid - 1
    return lo


SCALE_LEVELS = [1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500]


def scaling_curve(option: dict, usage: UsageProfile, levels: list[int] | None = None) -> list[dict]:
    """Replicas and cost needed for growing user counts with the chosen pod shape."""
    cap = option.get("max_users_per_replica") or 0
    if cap <= 0:
        return []
    levels = sorted(set((levels or SCALE_LEVELS) + [usage.concurrent_users]))
    rows = []
    for users in levels:
        r = math.ceil(users / cap)
        hr = r * option["replica_price_hr"]
        rows.append({"users": users, "replicas": r, "gpus": r * option["gpus_per_replica"], "price_hr": hr,
                     "monthly_cost": hr * usage.hours_per_day * 30, "current": users == usage.concurrent_users})
    return rows


def local_fit(spec: ModelSpec, usage: UsageProfile, system: dict, cal: float = 1.0) -> dict:
    acc = system.get("accelerator") or {}
    usable = acc.get("usable_gb", 0)
    kind = system.get("kind", "cpu")
    local_usage = UsageProfile(**{**asdict(usage), "concurrent_users": 1})
    precisions = (["native"] if spec.native_dtype == "native" and spec.disk_bytes else []) + LOCAL_PRECISIONS
    rows = []
    for p in precisions:
        if usage.workload != "inference":
            break
        mem = inference_memory(spec, local_usage, p, users=1)
        perf = _decode_perf(spec, local_usage, p, acc.get("bandwidth_gbs", 50) * cal, acc.get("tflops", 1) * cal, 1)
        rows.append({
            "precision": p, "label": PRECISION_LABEL.get(p, p), "need_gb": mem["total_gb"],
            "fits": mem["total_gb"] <= usable, "tps": perf["per_user_tps"], "ttft_s": perf["ttft_s"],
            "quality": QUALITY.get(p, 100),
        })
    fitting = [r for r in rows if r["fits"]]
    good = [r for r in fitting if r["tps"] >= min(usage.target_tokens_per_sec, 8) * 0.5]
    best = (good or fitting or [None])[0]
    runtime = {"apple": "MLX (mlx-lm) or llama.cpp with Metal", "cuda": "vLLM or llama.cpp (CUDA)", "cpu": "llama.cpp with a GGUF quant"}[kind]
    training_ok = None
    if usage.workload != "inference":
        need = training_memory(spec, usage)["total_gb"]
        training_ok = {"need_gb": need, "fits": need <= usable}
    return {
        "usable_gb": usable, "machine": acc.get("name"), "rows": rows, "recommended": best,
        "runtime": runtime, "training": training_ok, "calibrated": cal != 1.0,
        "verdict": (
            f"Runs locally at {best['label']} (~{best['tps']:.0f} tok/s)" if best
            else "Too large for this machine - use a smaller model, a heavier quant, or a cloud GPU"
        ),
    }


def plan(spec: ModelSpec, usage: UsageProfile, system: dict | None = None, gpus: list[GPU] | None = None,
         calibration: dict[str, float] | None = None) -> dict:
    """`calibration` maps a GPU id (or "local") to measured/predicted speed from load tests."""
    gpus = gpus or load_gpus()
    calibration = calibration or {}
    if usage.workload != "inference":
        precisions = [usage.workload]
    elif usage.precision in ("auto", ""):
        precisions = ["bf16", "fp8", "int4"] + (["native"] if spec.native_dtype == "native" else [])
    else:
        precisions = [usage.precision]

    options = []
    shapes: dict[tuple[str, str], list[dict]] = {}
    for gpu in gpus:
        for p in precisions:
            if p == "fp8" and not gpu.fp8:
                continue
            cal = calibration.get(gpu.id, 1.0)
            candidates = [o for n in (1, 2, 4, 8) if (o := _gpu_option(spec, usage, gpu, n, p, cal))]
            if not candidates:
                continue
            shapes[(gpu.id, p)] = candidates
            meeting = [o for o in candidates if o["meets_target"]]
            if meeting:
                # cheapest way to serve everyone: bigger pods (scale up) vs more pods (scale out)
                options.append(min(meeting, key=lambda o: (o.get("job_cost") or o["price_hr"], o["replicas"], o["count"])))
            else:
                options.append(candidates[0])

    cost_key = (lambda o: o["job_cost"]) if usage.workload != "inference" else (lambda o: o["price_hr"])
    options.sort(key=lambda o: (not o["meets_target"], cost_key(o)))
    meeting = [o for o in options if o["meets_target"]]
    budget = usage.budget_per_month
    within = [o for o in meeting if not budget or (o.get("monthly_cost") or 0) <= budget]
    picks = {}
    if meeting:
        picks["best_value"] = (within or meeting)[0]
        if usage.workload == "inference":
            hq = [o for o in meeting if o["precision"] in ("bf16", "native")]
            if hq:
                picks["best_quality"] = hq[0]
            cap = picks["best_value"]["price_hr"] * 3
            fast = sorted((o for o in meeting if o["price_hr"] <= cap), key=lambda o: -o["per_user_tps"])
            if fast:
                picks["fastest"] = fast[0]
        else:
            picks["fastest"] = min(meeting, key=lambda o: o["train_hours"])
    elif options:
        picks["closest"] = options[0]

    memory = (
        training_memory(spec, usage) if usage.workload != "inference"
        else inference_memory(spec, usage, precisions[0] if precisions[0] != "fp8" else "bf16")
    )
    result = {
        "model": asdict(spec),
        "usage": asdict(usage),
        "memory": memory,
        "options": options[:40],
        "picks": picks,
        "assumptions": [
            "Decode speed is memory-bandwidth bound at ~60% efficiency; prefill/training compute at 35-45% MFU.",
            "KV cache in FP16, sized for the full context of every concurrent user.",
            "Multi-GPU uses tensor parallelism with ~15% loss per doubling.",
            "Prices are approximate RunPod on-demand rates - refresh them with your RunPod API key.",
        ],
    }
    if usage.workload == "inference" and (best := picks.get("best_value")):
        result["scaling"] = {
            "option": best,
            "curve": scaling_curve(best, usage),
            # same GPU type and precision, every pod shape: lets the UI contrast scale-up with scale-out
            "shapes": [o for o in shapes.get((best["gpu_id"], best["precision"]), []) if o["meets_target"]],
        }
        result["assumptions"].append(
            "Scale-out: identical replicas behind a load balancer; each replica holds as many users as its memory and "
            "the per-user speed target allow."
        )
    if calibration:
        result["assumptions"].append(
            "Calibrated with your load tests: " + ", ".join(f"{k} ×{v:.2f}" for k, v in sorted(calibration.items())) + ".")
    if system:
        result["local"] = local_fit(spec, usage, system, calibration.get("local", 1.0))
    return result
