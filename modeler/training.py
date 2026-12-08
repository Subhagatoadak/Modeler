"""Fine-tuning and custom neural-network heads, compiled to runnable jobs (this machine or a RunPod GPU).

Fine-tune: SFT (chat / instruction data), DPO (preference pairs) or continued pre-training (raw text / knowledge),
with LoRA, QLoRA (4-bit, NVIDIA) or full fine-tuning. Engines: PyTorch (CUDA / Apple MPS / CPU) or MLX (Apple,
SFT and continued pre-training). The result is a merged model folder you can deploy, quantize or quality-check.

Neural-network head: put your own layers (Linear / activation / dropout / norm / residual MLP) on top of a model's
hidden states and train it for classification, multi-label or regression. The backbone can stay frozen (fast:
embeddings are computed once), get LoRA adapters, or be fully trained. The saved model runs on the Task server.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from . import datasets as ds
from .quantize import UV_PY

OBJECTIVES = {"sft": "Supervised fine-tuning (chat / instruction data)",
              "dpo": "Preference tuning - DPO (prompt, chosen, rejected)",
              "cpt": "Continued pre-training (raw text / knowledge)"}
METHODS = {"lora": "LoRA adapters (recommended)", "qlora": "QLoRA - 4-bit base + LoRA (NVIDIA only)",
           "full": "Full fine-tune (all weights, needs much more memory)"}
HEAD_TASKS = {"classification": "Single-label classification", "multilabel": "Multi-label classification",
              "regression": "Regression (predict a number)"}
LAYER_TYPES = ("linear", "activation", "dropout", "layernorm", "batchnorm", "residual_mlp")
ACTIVATIONS = ("gelu", "relu", "silu", "tanh", "leaky_relu", "sigmoid")

FT_DEFAULTS = {
    "objective": "sft", "method": "lora", "engine": "torch",
    "dataset": {"source": "library", "name": "", "hf": "", "subset": "", "split": "train", "path": "",
                "fields": {}, "max_samples": 0, "eval_dataset": ""},
    "system_prompt": "",
    "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear", "num_layers": 16},
    "train": {"epochs": 2, "lr": 2e-4, "batch_size": 2, "grad_accum": 8, "max_seq_len": 1024, "warmup_ratio": 0.03,
              "weight_decay": 0.0, "gradient_checkpointing": True, "seed": 42, "eval_fraction": 0.05, "dpo_beta": 0.1,
              "train_on_prompt": False, "log_every": 5, "eval_every": 0},
    "output": {"dir": "", "merge": True},
}
HEAD_DEFAULTS = {
    "task": "classification", "pooling": "mean", "backbone_mode": "frozen",
    "layers": [{"type": "linear", "out": 256}, {"type": "activation", "fn": "gelu"}, {"type": "dropout", "p": 0.1}],
    "dataset": {"source": "library", "name": "", "hf": "", "subset": "", "split": "train", "path": "",
                "text_field": "text", "text_pair_field": "", "label_field": "label", "max_samples": 0},
    "lora": {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": "all-linear"},
    "train": {"epochs": 10, "lr": 1e-3, "backbone_lr": 2e-5, "batch_size": 32, "max_seq_len": 256, "seed": 42,
              "eval_fraction": 0.1, "class_weights": "balanced", "weight_decay": 0.01},
    "output": {"dir": ""},
}


class TrainError(ValueError):
    pass


def _merge(defaults: dict, cfg: dict) -> dict:
    out = {}
    for k, v in defaults.items():
        c = (cfg or {}).get(k)
        out[k] = {**v, **(c or {})} if isinstance(v, dict) else (c if c is not None else v)
    for k, v in (cfg or {}).items():
        out.setdefault(k, v)
    return out


# ------------------------------------------------------------------ validation
def validate_finetune(cfg: dict, system_kind: str) -> tuple[dict, list[str], list[str]]:
    c = _merge(FT_DEFAULTS, cfg)
    errors, warnings = [], []
    if not str(c.get("base") or "").strip():
        errors.append("choose the base model")
    if c["objective"] not in OBJECTIVES:
        errors.append("unknown objective")
    if c["method"] not in METHODS:
        errors.append("unknown method")
    if c["engine"] == "mlx":
        if system_kind != "apple":
            errors.append("the MLX engine needs an Apple Silicon Mac - use PyTorch")
        if c["objective"] == "dpo":
            errors.append("MLX fine-tuning supports SFT and continued pre-training - use PyTorch for DPO")
        if c["method"] == "qlora":
            warnings.append("MLX: QLoRA happens automatically when the base model is already 4-bit MLX; using LoRA")
    elif c["method"] == "qlora" and system_kind != "cuda":
        warnings.append("QLoRA needs an NVIDIA GPU - fine on RunPod; on this machine it will fail (use LoRA)")
    if c["objective"] == "dpo" and c["method"] == "full":
        warnings.append("full DPO loads a second (reference) copy of the model - LoRA needs half the memory")
    if c["method"] == "full":
        warnings.append("full fine-tuning needs roughly 16 bytes per parameter of memory (a 1B model ≈ 16 GB)")
    d = c["dataset"]
    if not (d.get("name") or d.get("hf") or d.get("path")):
        errors.append("choose a training dataset")
    t = c["train"]
    for k, lo, hi in (("epochs", 0.01, 100), ("lr", 1e-7, 1), ("batch_size", 1, 512), ("grad_accum", 1, 512),
                      ("max_seq_len", 32, 131072)):
        try:
            if not lo <= float(t[k]) <= hi:
                errors.append(f"{k} must be between {lo} and {hi}")
        except (TypeError, ValueError):
            errors.append(f"{k} must be a number")
    return c, errors, warnings


def validate_head(cfg: dict) -> tuple[dict, list[str], list[str]]:
    c = _merge(HEAD_DEFAULTS, cfg)
    errors, warnings = [], []
    if not str(c.get("base") or "").strip():
        errors.append("choose the backbone model")
    if c["task"] not in HEAD_TASKS:
        errors.append("unknown task")
    if c["pooling"] not in ("mean", "cls", "last", "max"):
        errors.append("pooling must be mean, cls, last or max")
    if c["backbone_mode"] not in ("frozen", "lora", "full"):
        errors.append("backbone must be frozen, lora or full")
    for i, layer in enumerate(c["layers"] or []):
        t = layer.get("type")
        if t not in LAYER_TYPES:
            errors.append(f"layer {i + 1}: unknown type {t!r}")
        elif t == "linear" and not (1 <= int(layer.get("out") or 0) <= 65536):
            errors.append(f"layer {i + 1}: linear needs an output size 1-65536")
        elif t == "activation" and layer.get("fn", "gelu") not in ACTIVATIONS:
            errors.append(f"layer {i + 1}: activation must be one of {', '.join(ACTIVATIONS)}")
        elif t == "dropout" and not 0 <= float(layer.get("p", 0.1)) < 1:
            errors.append(f"layer {i + 1}: dropout must be in [0, 1)")
        elif t == "residual_mlp" and not (1 <= int(layer.get("hidden") or 0) <= 65536):
            errors.append(f"layer {i + 1}: residual MLP needs a hidden size")
    d = c["dataset"]
    if not (d.get("name") or d.get("hf") or d.get("path")):
        errors.append("choose a labelled dataset")
    if c["backbone_mode"] == "frozen" and c["pooling"] == "last":
        warnings.append("last-token pooling suits decoder LLM backbones; use mean for encoders like BERT")
    return c, errors, warnings


def head_params(layers: list[dict], hidden: int, outputs: int) -> int:
    """Trainable parameters of the head (for the UI)."""
    n, d = 0, hidden
    for layer in layers:
        t = layer.get("type")
        if t == "linear":
            o = int(layer.get("out") or 0)
            n += d * o + o
            d = o
        elif t in ("layernorm", "batchnorm"):
            n += 2 * d
        elif t == "residual_mlp":
            h = int(layer.get("hidden") or 0)
            n += d * h + h + h * d + d + 2 * d
    return n + d * outputs + outputs


# ------------------------------------------------------------------ datasets inside jobs
def resolve_dataset(d: dict, root: Path, work: Path | None = None) -> tuple[dict, dict[str, str]]:
    """Library names → absolute paths. With `work` (a RunPod job) local files become uploads under work/uploads.
    Returns (dataset config for the script, {upload path: local file})."""
    d = dict(d)
    uploads: dict[str, str] = {}
    paths = []
    for key in ("name", "eval_dataset"):
        if d.get(key) and d.get("source", "library") == "library":
            p = ds.path_for(root, d[key])
            if not p.exists():
                raise TrainError(f"dataset {d[key]} not found in the library")
            paths.append((key, p))
    if d.get("path"):
        p = Path(d["path"]).expanduser()
        if not p.exists():
            raise TrainError(f"dataset file not found: {p}")
        paths.append(("name", p))
    resolved = {}
    for key, p in paths:
        if work is not None:
            rel = f"data/{key}-{p.name}"
            uploads[rel] = str(p)
            resolved[key] = f"{work}/uploads/{rel}"
        else:
            resolved[key] = str(p)
    d["files"] = [resolved["name"]] if "name" in resolved else []
    d["eval_files"] = [resolved["eval_dataset"]] if "eval_dataset" in resolved else []
    if not d["files"] and not d.get("hf"):
        raise TrainError("choose a training dataset")
    return d, uploads


# ------------------------------------------------------------------ fine-tune script (PyTorch)
FT_SCRIPT = r'''#!/usr/bin/env python3
"""Fine-tuning job generated by Modeler (SFT / DPO / continued pre-training · LoRA / QLoRA / full).
Edit CONFIG or the code freely; run with:  bash run_train.sh"""
import csv, json, math, os, random, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeler_data import to_messages, to_preference, to_text  # noqa: E402

CONFIG = json.loads(r"""__CONFIG__""")
OUT = Path(CONFIG["output"]["dir"]).expanduser()
OUT.mkdir(parents=True, exist_ok=True)
T = CONFIG["train"]
OBJ, METHOD = CONFIG["objective"], CONFIG["method"]


def log(*a):
    print(*a, flush=True)


def progress(**kw):
    print("PROGRESS " + json.dumps(kw), flush=True)


DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
if DEV == "cuda":
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
else:
    DTYPE = torch.float32  # MPS / CPU train in fp32 for stability
random.seed(T["seed"]); torch.manual_seed(T["seed"])
log(f"▶ device {DEV} · dtype {str(DTYPE).replace('torch.', '')} · {OBJ.upper()} · {METHOD}")


def read_file(p):
    p = Path(p)
    ext = p.suffix.lower()
    if ext in (".jsonl", ".ndjson"):
        with open(p, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    if ext == ".json":
        v = json.loads(p.read_text())
        return v if isinstance(v, list) else next((x for x in v.values() if isinstance(x, list)), [v])
    if ext in (".csv", ".tsv"):
        with open(p, encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ","))
    if ext == ".parquet":
        from datasets import load_dataset
        return [dict(r) for r in load_dataset("parquet", data_files=str(p), split="train")]
    return [{"text": l} for l in p.read_text().splitlines() if l.strip()]


def load_rows(files, hf=None):
    d = CONFIG["dataset"]
    rows = []
    for f in files:
        rows += read_file(f)
    if hf:
        from datasets import load_dataset
        h = load_dataset(hf, d.get("subset") or None, split=d.get("split") or "train")
        if d.get("max_samples"):
            h = h.shuffle(seed=T["seed"]).select(range(min(len(h), int(d["max_samples"]))))
        rows += [dict(r) for r in h]
    random.Random(T["seed"]).shuffle(rows)
    if d.get("max_samples"):
        rows = rows[: int(d["max_samples"])]
    return rows


from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup  # noqa: E402

BASE = CONFIG["base"]
TRC = bool(CONFIG.get("trust_remote_code"))
tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=TRC)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
HAS_TEMPLATE = bool(getattr(tok, "chat_template", None))
FIELDS = CONFIG["dataset"].get("fields") or {}
SYSTEM = CONFIG.get("system_prompt") or ""


def render(msgs, add_gen=False):
    if HAS_TEMPLATE:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)
    s = "".join(f"### {m['role'].capitalize()}:\n{m['content']}\n\n" for m in msgs)
    return s + ("### Assistant:\n" if add_gen else "")


def encode(text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not HAS_TEMPLATE and tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        ids = [tok.bos_token_id] + ids
    return ids


def with_system(msgs):
    return ([{"role": "system", "content": SYSTEM}] + msgs) if SYSTEM and msgs and msgs[0]["role"] != "system" else msgs


def completion(prompt_msgs, answer):
    """(ids, labels): prompt tokens masked unless train_on_prompt."""
    full = encode(render(prompt_msgs + [{"role": "assistant", "content": answer}]))
    if not HAS_TEMPLATE and tok.eos_token_id is not None:
        full.append(tok.eos_token_id)
    p = len(encode(render(prompt_msgs, add_gen=True)))
    full = full[: int(T["max_seq_len"])]
    labels = list(full) if T.get("train_on_prompt") else [-100] * min(p, len(full)) + full[p:]
    return (full, labels) if any(l != -100 for l in labels) else None


def build(rows):
    out, skipped = [], 0
    if OBJ == "cpt":
        stream = []
        for r in rows:
            t = to_text(r, FIELDS)
            if t:
                stream += encode(t) + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
        L = int(T["max_seq_len"])
        out = [(stream[i:i + L], stream[i:i + L]) for i in range(0, max(0, len(stream) - 16), L)]
        return out, 0
    for r in rows:
        if OBJ == "dpo":
            p = to_preference(r, FIELDS)
            if not p:
                skipped += 1
                continue
            pm = with_system(p["prompt"])
            c, j = completion(pm, p["chosen"]), completion(pm, p["rejected"])
            if c and j:
                out.append((c, j))
            else:
                skipped += 1
        else:
            msgs = to_messages(r, FIELDS)
            ex = completion(with_system(msgs[:-1]), msgs[-1]["content"]) if msgs else None
            if ex:
                out.append(ex)
            else:
                skipped += 1
    return out, skipped


d = CONFIG["dataset"]
rows = load_rows(d.get("files") or [], d.get("hf") or None)
examples, skipped = build(rows)
if d.get("eval_files"):
    eval_ex, _ = build(load_rows(d["eval_files"]))
    train_ex = examples
else:
    k = int(len(examples) * float(T.get("eval_fraction") or 0))
    k = min(k, 500)
    eval_ex, train_ex = examples[:k], examples[k:]
log(f"  {len(rows)} records → {len(train_ex)} train / {len(eval_ex)} eval examples" + (f" · {skipped} skipped (wrong format)" if skipped else ""))
if not train_ex:
    sys.exit("✖ no usable training examples - check the dataset format / field mapping")
if skipped and skipped > len(rows) * 0.5:
    log("⚠ more than half the records did not match the expected format")

# ---------------------------------------------------------------- model
kw = {"trust_remote_code": TRC}
if METHOD == "qlora":
    if DEV != "cuda":
        sys.exit("✖ QLoRA needs an NVIDIA GPU (bitsandbytes). Use LoRA on this machine, or run on RunPod.")
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                   bnb_4bit_compute_dtype=torch.bfloat16 if DTYPE == torch.bfloat16 else torch.float16)
    kw["device_map"] = {"": 0}
else:
    kw["torch_dtype"] = DTYPE
model = AutoModelForCausalLM.from_pretrained(BASE, **kw)
if METHOD != "qlora":
    model.to(DEV)
GC = bool(T.get("gradient_checkpointing"))
if GC:
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
if METHOD in ("lora", "qlora"):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if METHOD == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=GC)
    elif GC:
        model.enable_input_require_grads()
    L = CONFIG["lora"]
    tm = L.get("target_modules") or "all-linear"
    tm = tm if tm == "all-linear" else [x.strip() for x in str(tm).split(",") if x.strip()]
    model = get_peft_model(model, LoraConfig(r=int(L["r"]), lora_alpha=int(L["alpha"]), lora_dropout=float(L["dropout"]),
                                             target_modules=tm, task_type="CAUSAL_LM"))
ref_model = None
if OBJ == "dpo" and METHOD == "full":
    ref_model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=DTYPE, trust_remote_code=TRC).to(DEV).eval()
    for p_ in ref_model.parameters():
        p_.requires_grad_(False)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
log(f"  trainable parameters {trainable / 1e6:.1f}M of {total / 1e6:.0f}M ({100 * trainable / max(1, total):.2f}%)")


def pad(seqs, value):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (L - len(s)) for s in seqs], device=DEV)


def batch_tensors(pairs):
    ids = pad([p[0] for p in pairs], tok.pad_token_id)
    labels = pad([p[1] for p in pairs], -100)
    attn = pad([[1] * len(p[0]) for p in pairs], 0)
    return ids, labels, attn


def seq_logps(m, ids, labels, attn):
    logits = m(input_ids=ids, attention_mask=attn).logits[:, :-1].float()
    tgt = labels[:, 1:]
    mask = tgt != -100
    lp = torch.gather(logits.log_softmax(-1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1)


def dpo_loss(batch):
    pairs = [b[0] for b in batch] + [b[1] for b in batch]
    ids, labels, attn = batch_tensors(pairs)
    n = len(batch)
    pol = seq_logps(model, ids, labels, attn)
    with torch.no_grad():
        if ref_model is not None:
            ref = seq_logps(ref_model, ids, labels, attn)
        else:
            with model.disable_adapter():
                ref = seq_logps(model, ids, labels, attn)
    margin = (pol[:n] - ref[:n]) - (pol[n:] - ref[n:])
    beta = float(T.get("dpo_beta") or 0.1)
    return -F.logsigmoid(beta * margin).mean(), (margin > 0).float().mean().item()


def step_loss(batch):
    if OBJ == "dpo":
        return dpo_loss(batch)
    ids, labels, attn = batch_tensors(batch)
    return model(input_ids=ids, attention_mask=attn, labels=labels).loss, None


@torch.no_grad()
def evaluate():
    if not eval_ex:
        return None
    model.eval()
    losses, accs = [], []
    bs = max(1, int(T["batch_size"]))
    for i in range(0, len(eval_ex), bs):
        l, a = step_loss(eval_ex[i:i + bs])
        losses.append(l.item())
        if a is not None:
            accs.append(a)
    model.train()
    return sum(losses) / len(losses), (sum(accs) / len(accs) if accs else None)


bs, accum, epochs = int(T["batch_size"]), int(T["grad_accum"]), float(T["epochs"])
steps_per_epoch = math.ceil(len(train_ex) / (bs * accum))
total_steps = max(1, int(math.ceil(steps_per_epoch * epochs)))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(T["lr"]),
                        weight_decay=float(T.get("weight_decay") or 0))
sched = get_cosine_schedule_with_warmup(opt, int(total_steps * float(T.get("warmup_ratio") or 0)), total_steps)
log(f"  {total_steps} optimizer steps · batch {bs} × accumulation {accum} · {epochs:g} epochs")
progress(step=0, total=total_steps)
model.train()
step, t0, best = 0, time.time(), None
log_every, eval_every = max(1, int(T.get("log_every") or 5)), int(T.get("eval_every") or 0)
run_loss, run_n, run_acc = 0.0, 0, []
epoch = 0
while step < total_steps:
    order = list(range(len(train_ex)))
    random.Random(T["seed"] + epoch).shuffle(order)
    order.sort(key=lambda i: len(train_ex[i][0]) // 64)  # roughly length-grouped batches: less padding
    groups = [order[i:i + bs] for i in range(0, len(order), bs)]
    random.Random(T["seed"] + epoch).shuffle(groups)
    for gi in range(0, len(groups), accum):
        if step >= total_steps:
            break
        chunk = groups[gi:gi + accum]
        for g in chunk:
            loss, acc = step_loss([train_ex[i] for i in g])
            (loss / len(chunk)).backward()
            run_loss += loss.item(); run_n += 1
            if acc is not None:
                run_acc.append(acc)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % log_every == 0 or step == total_steps:
            el = time.time() - t0
            info = {"step": step, "total": total_steps, "loss": round(run_loss / max(1, run_n), 4),
                    "lr": sched.get_last_lr()[0], "epoch": round(step / steps_per_epoch, 2), "elapsed": round(el),
                    "eta": round(el / step * (total_steps - step))}
            if run_acc:
                info["reward_acc"] = round(sum(run_acc) / len(run_acc), 3)
            progress(**info)
            log(f"  step {step}/{total_steps} · loss {info['loss']:.4f} · lr {info['lr']:.2e} · eta {info['eta'] // 60}m{info['eta'] % 60:02d}s")
            run_loss, run_n, run_acc = 0.0, 0, []
        if (eval_every and step % eval_every == 0) or step % steps_per_epoch == 0 or step == total_steps:
            ev = evaluate()
            if ev:
                progress(step=step, total=total_steps, eval_loss=round(ev[0], 4), **({"eval_reward_acc": round(ev[1], 3)} if ev[1] is not None else {}))
                log(f"  eval loss {ev[0]:.4f}" + (f" · preference accuracy {ev[1]:.1%}" if ev[1] is not None else ""))
                best = ev[0] if best is None else min(best, ev[0])
    epoch += 1

# ---------------------------------------------------------------- a quick look at the result
if OBJ != "cpt":
    try:
        model.eval()
        if GC:
            model.config.use_cache = True
        samples = [to_messages(r, FIELDS) or (to_preference(r, FIELDS) or {}).get("prompt") for r in rows[:2]]
        for msgs in [m for m in samples if m][:2]:
            prompt = with_system(msgs[:-1] if msgs[-1]["role"] == "assistant" else msgs)
            ids = torch.tensor([encode(render(prompt, add_gen=True))], device=DEV)
            outp = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=120, do_sample=False,
                                  pad_token_id=tok.pad_token_id)
            log("  sample ▸ " + prompt[-1]["content"][:160].replace("\n", " "))
            log("         ◂ " + tok.decode(outp[0][ids.shape[1]:], skip_special_tokens=True)[:400].replace("\n", " "))
    except Exception as exc:  # the sample is only a preview
        log(f"  (sample generation skipped: {exc})")

# ---------------------------------------------------------------- save
SAVE_DTYPE = torch.bfloat16 if (DEV != "cuda" or torch.cuda.is_bf16_supported()) else torch.float16
meta = {"base": BASE, "objective": OBJ, "method": METHOD, "steps": step, "best_eval_loss": best, "trained_by": "Modeler"}
if METHOD in ("lora", "qlora"):
    model.save_pretrained(str(OUT / "adapter"))
    tok.save_pretrained(str(OUT / "adapter"))
    log(f"✔ adapter saved to {OUT / 'adapter'}")
if METHOD == "full" or CONFIG["output"].get("merge", True):
    log("  merging and saving the full model…")
    if METHOD == "qlora":
        from peft import PeftModel
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=SAVE_DTYPE, trust_remote_code=TRC)
        merged = PeftModel.from_pretrained(base, str(OUT / "adapter")).merge_and_unload()
    elif METHOD == "lora":
        merged = model.merge_and_unload()
    else:
        merged = model
    merged = merged.to("cpu", dtype=SAVE_DTYPE)
    merged.config.use_cache = True
    merged.save_pretrained(str(OUT / "model"), safe_serialization=True)
    tok.save_pretrained(str(OUT / "model"))
    (OUT / "model" / "modeler_train.json").write_text(json.dumps({**meta, "config": CONFIG}, indent=1, default=str))
    log(f"✔ fine-tuned model saved to {OUT / 'model'}")
(OUT / "modeler_train.json").write_text(json.dumps({**meta, "config": CONFIG}, indent=1, default=str))
progress(step=step, total=total_steps, done=True)
'''

# ------------------------------------------------------------------ MLX (Apple) data prep
MLX_PREP = r'''#!/usr/bin/env python3
"""Writes data/train.jsonl + data/valid.jsonl in mlx-lm's format and the iteration count."""
import csv, json, math, os, random, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeler_data import to_messages, to_text  # noqa: E402

CONFIG = json.loads(r"""__CONFIG__""")
T, D = CONFIG["train"], CONFIG["dataset"]
FIELDS, SYSTEM = D.get("fields") or {}, CONFIG.get("system_prompt") or ""


def read(p):
    p = Path(p)
    if p.suffix.lower() in (".csv", ".tsv"):
        with open(p, encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t" if p.suffix.lower() == ".tsv" else ","))
    if p.suffix.lower() == ".json":
        v = json.loads(p.read_text())
        return v if isinstance(v, list) else next((x for x in v.values() if isinstance(x, list)), [v])
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def rows_from(files):
    rows = [r for f in files for r in read(f)]
    if D.get("hf"):
        from datasets import load_dataset
        rows += [dict(r) for r in load_dataset(D["hf"], D.get("subset") or None, split=D.get("split") or "train")]
    return rows


def convert(rows):
    out = []
    for r in rows:
        if CONFIG["objective"] == "cpt":
            t = to_text(r, FIELDS)
            if t:
                out.append({"text": t})
        else:
            m = to_messages(r, FIELDS)
            if m:
                if SYSTEM and m[0]["role"] != "system":
                    m = [{"role": "system", "content": SYSTEM}] + m
                out.append({"messages": m})
    return out


rows = convert(rows_from(D.get("files") or []))
random.Random(T["seed"]).shuffle(rows)
if D.get("max_samples"):
    rows = rows[: int(D["max_samples"])]
valid = convert(rows_from(D["eval_files"])) if D.get("eval_files") else []
bs = int(T["batch_size"])
if not valid:  # mlx-lm needs at least one full batch of validation rows
    k = max(bs, min(500, int(len(rows) * float(T.get("eval_fraction") or 0.05))))
    if len(rows) - k >= bs:
        valid, rows = rows[:k], rows[k:]
    else:  # tiny dataset: validate on a copy of some training rows rather than fail
        valid = rows[:bs]
if len(valid) < bs:
    valid = (valid * bs)[:bs]
if not rows:
    sys.exit("✖ no usable training examples - check the dataset format")
Path("data").mkdir(exist_ok=True)
for name, rs in (("train", rows), ("valid", valid)):
    with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
iters = max(1, math.ceil(len(rows) / int(T["batch_size"]) * float(T["epochs"])))
Path("data/iters").write_text(str(iters))
print(f"  {len(rows)} train / {len(valid)} valid examples → {iters} iterations", flush=True)
print("PROGRESS " + json.dumps({"step": 0, "total": iters}), flush=True)
'''


def _write_run(lines: list[str]) -> str:
    return "\n".join(["#!/usr/bin/env bash", "# Generated by Modeler.", "set -euo pipefail", *lines]) + "\n"


def compile_finetune(cfg: dict, out_dir: str, system_kind: str, root: Path, work: str | None = None) -> dict:
    """Files for a fine-tuning run. `work` = remote working dir (RunPod); local dataset files become uploads."""
    c, errors, warnings = validate_finetune(cfg, "cuda" if work else system_kind)
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "files": {}}
    try:
        c["dataset"], uploads = resolve_dataset(c["dataset"], root, Path(work) if work else None)
    except TrainError as exc:
        return {"ok": False, "errors": [str(exc)], "warnings": warnings, "files": {}}
    out = Path(out_dir).expanduser() if not work else Path(out_dir)
    c["output"]["dir"] = str(out)
    if not work and not Path(str(c["base"])).expanduser().exists() and "/" not in str(c["base"]):
        return {"ok": False, "errors": ["the base model is neither a folder on this machine nor a Hugging Face repo id"],
                "warnings": warnings, "files": {}}
    if not work and Path(str(c["base"])).expanduser().exists():
        c["base"] = str(Path(str(c["base"])).expanduser())
    q = shlex.quote
    files = {"modeler_data.py": ds.DATAFMT.lstrip(), "train_config.json": json.dumps(c, indent=2)}
    here = str(out)
    if c["engine"] == "mlx":
        files["prepare_mlx.py"] = MLX_PREP.replace("__CONFIG__", json.dumps(c))
        L, T = c["lora"], c["train"]
        mlx_cfg = {
            "model": c["base"], "train": True, "data": "data", "fine_tune_type": "full" if c["method"] == "full" else "lora",
            "batch_size": int(T["batch_size"]), "learning_rate": float(T["lr"]), "max_seq_length": int(T["max_seq_len"]),
            "num_layers": int(L.get("num_layers") or 16), "adapter_path": "adapter", "seed": int(T["seed"]),
            "mask_prompt": c["objective"] == "sft" and not T.get("train_on_prompt"), "grad_checkpoint": bool(T.get("gradient_checkpointing")),
            "steps_per_report": int(T.get("log_every") or 5), "steps_per_eval": 100, "val_batches": 25, "save_every": 200,
            "lora_parameters": {"rank": int(L["r"]), "scale": float(L["alpha"]) / max(1, int(L["r"])), "dropout": float(L["dropout"])},
        }
        files["mlx_config.yaml"] = "\n".join(f"{k}: {json.dumps(v)}" for k, v in mlx_cfg.items()) + "\n"
        py = " ".join(UV_PY)
        merge = c["output"].get("merge", True) or c["method"] == "full"
        lines = [f"cd {q(here)}", f"{py} --with datasets python prepare_mlx.py",
                 'ITERS=$(cat data/iters)',
                 f"uvx --python 3.12 --from mlx-lm mlx_lm.lora -c mlx_config.yaml --iters \"$ITERS\""]
        if merge:
            lines.append(f"uvx --python 3.12 --from mlx-lm mlx_lm.fuse --model {q(str(c['base']))} --adapter-path adapter --save-path model")
        lines.append('echo "PROGRESS {\\"done\\": true}"')
        lines.append(f'echo "✔ fine-tuned model saved to {here}/model"' if merge else f'echo "✔ adapter saved to {here}/adapter"')
        files["run_train.sh"] = _write_run(lines)
    else:
        files["train.py"] = FT_SCRIPT.replace("__CONFIG__", json.dumps(c, indent=2))
        pkgs = ["torch", "transformers>=4.45", "accelerate", "datasets"]
        if c["method"] in ("lora", "qlora"):
            pkgs.append("peft>=0.12")
        if c["method"] == "qlora":
            pkgs.append("bitsandbytes")
        withs = " ".join(f"--with {q(p)}" for p in pkgs)
        files["run_train.sh"] = _write_run([f"cd {q(here)}", f"{' '.join(UV_PY)} {withs} python train.py"])
    files["README.md"] = (f"# Fine-tune · {OBJECTIVES[c['objective']]}\n\nBase: `{c['base']}` · method: {METHODS[c['method']]} · "
                          f"engine: {c['engine']}\n\nRun: `bash run_train.sh`. Output: `{c['output']['dir']}/model`.\n")
    return {"ok": True, "errors": [], "warnings": warnings, "files": files, "out_dir": str(out), "uploads": uploads,
            "config": c, "result": str(out / "model")}


# ------------------------------------------------------------------ neural-network head
HEAD_LIB = r'''"""Modeler neural-network head: layers on top of a transformer's pooled hidden state. Used for training and serving."""
import json
from pathlib import Path

import torch
import torch.nn as nn

ACT = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh, "leaky_relu": nn.LeakyReLU, "sigmoid": nn.Sigmoid}


class ResidualMLP(nn.Module):
    def __init__(self, d, hidden, act="gelu", p=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.net = nn.Sequential(nn.Linear(d, hidden), ACT.get(act, nn.GELU)(), nn.Dropout(p), nn.Linear(hidden, d))

    def forward(self, x):
        return x + self.net(self.norm(x))


def build_head(layers, in_dim, out_dim):
    mods, d = [], in_dim
    for L in layers or []:
        t = L.get("type")
        if t == "linear":
            mods.append(nn.Linear(d, int(L["out"])))
            d = int(L["out"])
        elif t == "activation":
            mods.append(ACT[L.get("fn", "gelu")]())
        elif t == "dropout":
            mods.append(nn.Dropout(float(L.get("p", 0.1))))
        elif t == "layernorm":
            mods.append(nn.LayerNorm(d))
        elif t == "batchnorm":
            mods.append(nn.BatchNorm1d(d))
        elif t == "residual_mlp":
            mods.append(ResidualMLP(d, int(L["hidden"]), L.get("fn", "gelu"), float(L.get("p", 0.1))))
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


def pool(hidden, mask, how):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    if how == "cls":
        return hidden[:, 0]
    if how == "max":
        return hidden.masked_fill(mask == 0, -1e4).max(1).values
    if how == "last":  # last non-padding token (right padding)
        idx = mask.squeeze(-1).sum(1).long().clamp(min=1) - 1
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), idx]
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)


class Predictor:
    """Loads a saved head model folder and predicts for a list of texts."""

    def __init__(self, model_dir, device=None):
        from transformers import AutoModel, AutoTokenizer
        d = Path(model_dir)
        self.spec = json.loads((d / "modeler_head.json").read_text())
        self.dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(str(d))
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        self.backbone = AutoModel.from_pretrained(str(d), torch_dtype=torch.float32).to(self.dev).eval()
        self.head = build_head(self.spec["layers"], self.spec["hidden_size"], self.spec["num_outputs"]).to(self.dev).eval()
        self.head.load_state_dict(torch.load(str(d / "modeler_head.pt"), map_location=self.dev))

    @torch.no_grad()
    def predict(self, texts, pairs=None, top_k=3):
        s = self.spec
        enc = self.tok(list(texts), list(pairs) if pairs else None, truncation=True, max_length=s.get("max_seq_len", 256),
                       padding=True, return_tensors="pt").to(self.dev)
        h = self.backbone(**enc).last_hidden_state.float()
        out = self.head(pool(h, enc["attention_mask"], s["pooling"]))
        res = []
        for row in out:
            if s["task"] == "regression":
                v = row[0].item() * s.get("y_std", 1.0) + s.get("y_mean", 0.0)
                res.append([{"label": s.get("target", "value"), "score": v}])
            elif s["task"] == "multilabel":
                p = torch.sigmoid(row).tolist()
                res.append(sorted(({"label": s["labels"][i], "score": p[i]} for i in range(len(p))), key=lambda x: -x["score"]))
            else:
                p = torch.softmax(row, -1).tolist()
                res.append(sorted(({"label": s["labels"][i], "score": p[i]} for i in range(len(p))), key=lambda x: -x["score"])[:top_k])
        return res
'''

HEAD_SCRIPT = r'''#!/usr/bin/env python3
"""Train a neural-network head on top of a transformer (generated by Modeler). Run: bash run_head.sh"""
import csv, json, math, os, random, sys, time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeler_head import build_head, pool  # noqa: E402

CONFIG = json.loads(r"""__CONFIG__""")
T, D = CONFIG["train"], CONFIG["dataset"]
OUT = Path(CONFIG["output"]["dir"]).expanduser()
TASK, MODE = CONFIG["task"], CONFIG["backbone_mode"]


def log(*a):
    print(*a, flush=True)


def progress(**kw):
    print("PROGRESS " + json.dumps(kw), flush=True)


DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
random.seed(T["seed"]); torch.manual_seed(T["seed"])


def read(p):
    p = Path(p)
    ext = p.suffix.lower()
    if ext in (".csv", ".tsv"):
        with open(p, encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ","))
    if ext == ".json":
        v = json.loads(p.read_text())
        return v if isinstance(v, list) else next((x for x in v.values() if isinstance(x, list)), [v])
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


rows = [r for f in D.get("files") or [] for r in read(f)]
if D.get("hf"):
    from datasets import load_dataset
    rows += [dict(r) for r in load_dataset(D["hf"], D.get("subset") or None, split=D.get("split") or "train")]
tf, pf, lf = D.get("text_field") or "text", D.get("text_pair_field") or "", D.get("label_field") or "label"
rows = [r for r in rows if r.get(tf) not in (None, "") and r.get(lf) not in (None, "")]
random.Random(T["seed"]).shuffle(rows)
if D.get("max_samples"):
    rows = rows[: int(D["max_samples"])]
if len(rows) < 4:
    sys.exit(f"✖ need labelled rows with '{tf}' and '{lf}' fields - found {len(rows)}")

# ---------------------------------------------------------------- targets
spec = {"task": TASK, "pooling": CONFIG["pooling"], "layers": CONFIG["layers"], "max_seq_len": int(T["max_seq_len"]),
        "text_field": tf, "text_pair_field": pf, "base": CONFIG["base"]}
if TASK == "regression":
    ys = [float(r[lf]) for r in rows]
    mean = sum(ys) / len(ys)
    std = (sum((y - mean) ** 2 for y in ys) / len(ys)) ** 0.5 or 1.0
    spec.update(y_mean=mean, y_std=std, target=lf, num_outputs=1)
    Y = torch.tensor([[(y - mean) / std] for y in ys])
elif TASK == "multilabel":
    def labs(v):
        return [str(x) for x in v] if isinstance(v, list) else [x.strip() for x in str(v).split(",") if x.strip()]
    labels = sorted({l for r in rows for l in labs(r[lf])})
    spec.update(labels=labels, num_outputs=len(labels))
    Y = torch.tensor([[1.0 if l in labs(r[lf]) else 0.0 for l in labels] for r in rows])
else:
    labels = sorted({str(r[lf]) for r in rows})
    if len(labels) < 2:
        sys.exit("✖ classification needs at least two different labels")
    spec.update(labels=labels, num_outputs=len(labels))
    Y = torch.tensor([labels.index(str(r[lf])) for r in rows])
texts = [str(r[tf]) for r in rows]
pairs = [str(r.get(pf, "")) for r in rows] if pf else None
k = max(1, int(len(rows) * float(T.get("eval_fraction") or 0.1)))
idx_eval, idx_train = list(range(k)), list(range(k, len(rows)))
log(f"▶ {TASK} · {len(idx_train)} train / {len(idx_eval)} eval rows" + (f" · {len(spec.get('labels', []))} labels" if spec.get("labels") else "") + f" · device {DEV}")

# ---------------------------------------------------------------- backbone + head
from transformers import AutoModel, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(CONFIG["base"], trust_remote_code=bool(CONFIG.get("trust_remote_code")))
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
backbone = AutoModel.from_pretrained(CONFIG["base"], torch_dtype=torch.float32, trust_remote_code=bool(CONFIG.get("trust_remote_code"))).to(DEV)
hidden = getattr(backbone.config, "hidden_size", None) or getattr(backbone.config, "d_model", None) or backbone.config.to_dict().get("dim")
spec["hidden_size"] = int(hidden)
if MODE == "lora":
    from peft import LoraConfig, get_peft_model
    L = CONFIG["lora"]
    tm = L.get("target_modules") or "all-linear"
    backbone = get_peft_model(backbone, LoraConfig(r=int(L["r"]), lora_alpha=int(L["alpha"]), lora_dropout=float(L["dropout"]),
                                                   target_modules=tm if tm == "all-linear" else [x.strip() for x in tm.split(",")]))
elif MODE == "frozen":
    for p_ in backbone.parameters():
        p_.requires_grad_(False)
    backbone.eval()
head = build_head(CONFIG["layers"], spec["hidden_size"], spec["num_outputs"]).to(DEV)
log(f"  head: {sum(p.numel() for p in head.parameters()) / 1e3:.1f}K parameters · backbone {MODE} ({sum(p.numel() for p in backbone.parameters()) / 1e6:.0f}M)")
L_MAX = int(T["max_seq_len"])


def encode(ix):
    return tok([texts[i] for i in ix], [pairs[i] for i in ix] if pairs else None, truncation=True, max_length=L_MAX,
               padding=True, return_tensors="pt").to(DEV)


def features(ix):
    enc = encode(ix)
    h = backbone(**enc).last_hidden_state.float()
    return pool(h, enc["attention_mask"], CONFIG["pooling"])


bs = int(T["batch_size"])
cache = None
if MODE == "frozen":  # embeddings never change: compute them once, then the head trains in seconds
    log("  computing backbone features once (frozen backbone)…")
    feats = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            feats.append(features(list(range(i, min(len(rows), i + bs)))).cpu())
            if (i // bs) % 20 == 0:
                progress(phase="features", done=min(len(rows), i + bs), total=len(rows))
    cache = torch.cat(feats)

if TASK == "regression":
    loss_fn = nn.MSELoss()
elif TASK == "multilabel":
    loss_fn = nn.BCEWithLogitsLoss()
else:
    w = None
    if T.get("class_weights") == "balanced":
        counts = torch.bincount(Y[idx_train], minlength=len(labels)).float().clamp(min=1)
        w = (counts.sum() / (len(labels) * counts)).to(DEV)
    loss_fn = nn.CrossEntropyLoss(weight=w)

groups = [{"params": head.parameters(), "lr": float(T["lr"])}]
if MODE != "frozen":
    groups.append({"params": [p for p in backbone.parameters() if p.requires_grad], "lr": float(T["backbone_lr"])})
opt = torch.optim.AdamW(groups, weight_decay=float(T.get("weight_decay") or 0))
epochs = int(math.ceil(float(T["epochs"])))
steps = epochs * math.ceil(len(idx_train) / bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=max(1, steps), pct_start=0.1)


def forward(ix):
    x = cache[ix].to(DEV) if cache is not None else features(ix)
    return head(x)


@torch.no_grad()
def evaluate():
    head.eval()
    if MODE != "frozen":
        backbone.eval()
    preds = torch.cat([forward(idx_eval[i:i + bs]).cpu() for i in range(0, len(idx_eval), bs)])
    y = Y[idx_eval]
    head.train()
    if MODE != "frozen":
        backbone.train()
    if TASK == "regression":
        err = (preds - y) * spec["y_std"]
        return {"mae": err.abs().mean().item(), "rmse": err.pow(2).mean().sqrt().item()}, -err.abs().mean().item()
    if TASK == "multilabel":
        p = (torch.sigmoid(preds) > 0.5).float()
        tp, fp, fn = (p * y).sum().item(), (p * (1 - y)).sum().item(), ((1 - p) * y).sum().item()
        f1 = 2 * tp / max(1e-9, 2 * tp + fp + fn)
        return {"micro_f1": f1, "exact_match": (p == y).all(1).float().mean().item()}, f1
    p = preds.argmax(-1)
    acc = (p == y).float().mean().item()
    f1s = []
    for c in range(len(labels)):
        tp = ((p == c) & (y == c)).sum().item(); fp = ((p == c) & (y != c)).sum().item(); fn = ((p != c) & (y == c)).sum().item()
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    f1 = sum(f1s) / max(1, len(f1s))
    return {"accuracy": acc, "macro_f1": f1}, f1


best, best_state, step, t0 = None, None, 0, time.time()
progress(step=0, total=steps)
for ep in range(epochs):
    order = idx_train[:]
    random.Random(T["seed"] + ep).shuffle(order)
    tot, n = 0.0, 0
    for i in range(0, len(order), bs):
        ix = order[i:i + bs]
        out = forward(ix)
        y = Y[ix].to(DEV)
        loss = loss_fn(out, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]] if MODE != "frozen" else head.parameters(), 1.0)
        opt.step(); sched.step()
        step += 1; tot += loss.item(); n += 1
    metrics, score = evaluate()
    el = time.time() - t0
    progress(step=step, total=steps, loss=round(tot / max(1, n), 4), epoch=ep + 1, elapsed=round(el),
             eta=round(el / step * (steps - step)), **{k: round(v, 4) for k, v in metrics.items()})
    log(f"  epoch {ep + 1}/{epochs} · loss {tot / max(1, n):.4f} · " + " · ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
    if best is None or score > best:
        best = score
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        spec["metrics"] = metrics

# ---------------------------------------------------------------- save (self-contained folder, runs on the Task server)
OUT.mkdir(parents=True, exist_ok=True)
model_dir = OUT / "model"
model_dir.mkdir(exist_ok=True)
if MODE == "lora":
    backbone = backbone.merge_and_unload()
backbone.save_pretrained(str(model_dir), safe_serialization=True)
tok.save_pretrained(str(model_dir))
torch.save(best_state, str(model_dir / "modeler_head.pt"))
(model_dir / "modeler_head.json").write_text(json.dumps(spec, indent=1))
(model_dir / "modeler_head.py").write_text((Path(__file__).parent / "modeler_head.py").read_text())
progress(step=step, total=steps, done=True)
log(f"✔ model + head saved to {model_dir} - best " + " · ".join(f"{k} {v:.4f}" for k, v in spec["metrics"].items()))
'''


def compile_head(cfg: dict, out_dir: str, root: Path, work: str | None = None) -> dict:
    c, errors, warnings = validate_head(cfg)
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "files": {}}
    try:
        c["dataset"], uploads = resolve_dataset(c["dataset"], root, Path(work) if work else None)
    except TrainError as exc:
        return {"ok": False, "errors": [str(exc)], "warnings": warnings, "files": {}}
    out = Path(out_dir).expanduser() if not work else Path(out_dir)
    c["output"]["dir"] = str(out)
    if not work and Path(str(c["base"])).expanduser().exists():
        c["base"] = str(Path(str(c["base"])).expanduser())
    q = shlex.quote
    here = str(out)
    pkgs = ["torch", "transformers>=4.45", "datasets"] + (["peft>=0.12"] if c["backbone_mode"] == "lora" else [])
    files = {"modeler_head.py": HEAD_LIB.lstrip(), "train_head.py": HEAD_SCRIPT.replace("__CONFIG__", json.dumps(c, indent=2)),
             "head_config.json": json.dumps(c, indent=2),
             "run_head.sh": _write_run([f"cd {q(here)}", f"{' '.join(UV_PY)} {' '.join('--with ' + q(p) for p in pkgs)} python train_head.py"])}
    return {"ok": True, "errors": [], "warnings": warnings, "files": files, "out_dir": str(out), "uploads": uploads,
            "config": c, "result": str(out / "model")}


def write_files(out_dir: str, files: dict[str, str]) -> None:
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        if "/" in name or name.startswith("."):
            raise TrainError(f"bad file name {name}")
        p = out / name
        p.write_text(content)
        if name.endswith(".sh"):
            p.chmod(0o755)
