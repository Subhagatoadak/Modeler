"""Quality check: compare perplexity of an original model and its quantized / distilled version.

Both models are scored on the same text with the same method as llama.cpp's ``llama-perplexity``:
the text is cut into windows of ``ctx`` tokens and only the second half of each window is scored,
so every scored token has at least ctx/2 tokens of context. Lower perplexity is better; the score
shown to the user is ``100 * ppl(original) / ppl(candidate)`` ("keeps ~96% of the original quality").

Runtimes: GGUF files use ``llama-perplexity``; other models use MLX on Apple Silicon and
PyTorch + transformers elsewhere. Perplexities from different runtimes are not exactly
comparable, so the UI warns when the two models use different ones.
"""

from __future__ import annotations

import json
import re
import shlex
import time
from pathlib import Path

from .config import app_dir
from .deploy import pick_gguf
from .quantize import UV_PY
from .util import which

CTX = 256

# Original text written for this check (no licensing questions): mixed topics, plain English prose.
EVAL_TEXT = """\
The harbour town woke slowly in winter. Fishing boats rocked against the pier while gulls argued over the
remains of yesterday's catch, and the baker on the corner lit his ovens long before the first customers
arrived. Most mornings the fog lifted by nine, revealing the grey line of the breakwater and, beyond it, the
open sea that had shaped every family in the town for three hundred years.

A modern computer stores numbers in binary, a system that uses only the digits zero and one. Each digit is
called a bit, and eight bits form a byte. Larger quantities follow by powers of two: a kilobyte holds 1,024
bytes, a megabyte about a million, and a gigabyte about a billion. When engineers describe the memory of a
graphics card, they usually mean how many gigabytes of fast memory sit next to the processor, because moving
data between memory and the chip is often slower than the arithmetic itself.

Photosynthesis is the process by which plants, algae and some bacteria turn light into chemical energy.
Inside the chloroplast, pigments such as chlorophyll absorb mostly red and blue light and reflect green,
which is why leaves look green to us. The captured energy splits water molecules, releasing oxygen as a
by-product, and the remaining energy is used to build sugars from carbon dioxide taken from the air. Almost
all life on land depends, directly or indirectly, on this quiet chemistry.

To make a simple tomato sauce, warm a generous spoonful of olive oil in a wide pan and add two cloves of
finely sliced garlic. Cook them gently until they smell sweet but have not browned, then add a tin of whole
tomatoes, crushing them with the back of a wooden spoon. Season with salt, let the sauce simmer for twenty
minutes until it thickens, and finish with torn basil leaves. The sauce keeps for several days in the fridge
and improves overnight.

The history of timekeeping is a story of steadily shrinking errors. Sundials told the hour only when the sky
was clear, and water clocks drifted as the temperature changed. Mechanical clocks appeared in European towers
in the fourteenth century, but they could lose a quarter of an hour each day. The pendulum, studied by Galileo
and built into clocks by Huygens, reduced that error to seconds. Today atomic clocks, which count the
vibrations of caesium atoms, would lose less than a second in millions of years.

When you write a function in a programming language, you give a name to a sequence of steps so that you can
use it again. A good function does one thing, has a clear name, and accepts its inputs as parameters instead
of reading hidden global state. For example, a function that calculates the average of a list should return
a value rather than print it, because the caller may want to store the result, compare it, or show it in a
different format. Small, well-named functions make programs easier to test and to change.

Mountains form over millions of years, usually where the plates of the Earth's crust collide. When two
continental plates push against each other, neither sinks easily, so the rock folds and rises. The Himalayas
are still growing by a few millimetres each year as the Indian plate presses north into Asia. At the same
time, rain, ice and wind wear the peaks down, carrying sediment into rivers and, eventually, into the sea,
where it may one day become rock again.

Learning a new language as an adult is slower than it is for children, but adults have advantages too. They
can study grammar deliberately, use dictionaries well, and connect new words to things they already know.
Research suggests that regular short practice beats occasional long sessions, and that speaking early, even
with mistakes, builds confidence faster than waiting until everything feels perfect. Listening to the radio,
reading simple books and talking with patient friends all help the new sounds become familiar.

A small business owner preparing for the busy season has to balance several risks at once. Ordering too much
stock ties up money and storage space, while ordering too little means lost sales and disappointed customers.
Many owners look at last year's sales, adjust for any change in prices or local events, and keep a modest
buffer for their best sellers. They also agree delivery dates with suppliers in advance, because a late
shipment in December can cost more than a small discount earned in October.

The night sky changes with the seasons because the Earth moves around the Sun. In the northern winter, the
bright stars of Orion rise in the east after sunset, while in summer the Milky Way stretches across the sky
from Cassiopeia to Sagittarius. Planets wander slowly against the fixed stars, which is where their name,
from the Greek word for wanderer, comes from. With a pair of ordinary binoculars, anyone can see the moons
of Jupiter as tiny points of light lined up beside the planet.

Good sleep is one of the simplest ways to improve health. Adults generally need between seven and nine hours
each night, and keeping a regular schedule, even at weekends, helps the body's internal clock. Bright screens
late in the evening can delay sleep, as can caffeine taken in the afternoon. A cool, dark and quiet bedroom,
a short walk during the day, and a few minutes of calm reading before bed are habits that many people find
helpful.

Back in the harbour town, the evening ferry sounded its horn as it rounded the breakwater. Children ran along
the sea wall to watch it dock, and the lights of the cafes came on one by one. The fishermen mended their nets
under the lamps, talking about the weather, the price of fuel and the new boat that the Carter family had
bought from a yard further up the coast. By ten o'clock the streets were quiet again, and only the sound of
the water against the stones remained.
"""

PPL_PY = r'''
"""Perplexity of one model on eval_text.txt (second half of each window scored, like llama-perplexity)."""
import json, math, sys
mode, path, role, ctx = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
text = open(sys.argv[5], encoding="utf-8").read()
nll, n = 0.0, 0
if mode == "mlx":
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load
    model, tok = load(path)
    ids = tok.encode(text)
    for i in range(0, len(ids) - ctx + 1, ctx):
        chunk = mx.array(ids[i:i + ctx])[None]
        lp = nn.losses.cross_entropy(model(chunk[:, :-1]), chunk[:, 1:], reduction="none")
        seg = lp[:, ctx // 2 - 1:]
        nll += seg.sum().item(); n += seg.size
else:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map=dev if dev != "cpu" else None)
    model.eval()
    ids = tok(text, return_tensors="pt").input_ids[0]
    with torch.no_grad():
        for i in range(0, len(ids) - ctx + 1, ctx):
            chunk = ids[i:i + ctx].unsqueeze(0).to(model.device)
            logits = model(chunk[:, :-1]).logits.float()
            lp = torch.nn.functional.cross_entropy(logits[0], chunk[0, 1:], reduction="none")
            seg = lp[ctx // 2 - 1:]
            nll += seg.sum().item(); n += seg.numel()
if not n:
    sys.exit("text too short for this context size")
print("MODELER_PPL " + json.dumps({"role": role, "ppl": math.exp(nll / n), "tokens": n, "runtime": mode}), flush=True)
'''


def model_runtime(path: str, system_kind: str) -> tuple[str, str]:
    """(runtime, target) for a model path: ("gguf", file) | ("mlx", dir) | ("torch", dir)."""
    p = Path(path).expanduser()
    if not p.exists():
        raise ValueError(f"not found: {p}")
    gguf = pick_gguf(p)
    if gguf and (p.is_file() or not (p / "config.json").exists()):
        return "gguf", str(gguf)
    if not (p / "config.json").exists():
        raise ValueError(f"{p.name}: no config.json or .gguf file - not a model folder")
    return ("mlx" if system_kind == "apple" else "torch"), str(p)


def build(baseline: str, candidate: str, out_dir: str, system_kind: str, text_path: str | None = None,
          ctx: int = CTX) -> dict:
    """Write quality_check.sh (+ helpers) into out_dir. Returns {"files", "cmd", "runtimes", "notes"}."""
    out = Path(out_dir)
    q = shlex.quote
    text = Path(text_path).expanduser().read_text(encoding="utf-8") if text_path else EVAL_TEXT
    files = {"eval_text.txt": text, "ppl.py": PPL_PY.lstrip()}
    lines = ["#!/usr/bin/env bash", "# Generated by Modeler: perplexity of the original vs the new model.",
             "set -uo pipefail", f'cd {q(str(out))}', ""]
    runtimes, notes = {}, []
    for role, path in (("baseline", baseline), ("candidate", candidate)):
        rt, target = model_runtime(path, system_kind)
        runtimes[role] = rt
        lines.append(f'echo "── {role}: {Path(target).name} ({rt})"')
        if rt == "gguf":
            binary = which("llama-perplexity") or "llama-perplexity"
            lines += [
                f"out=$({q(binary)} -m {q(target)} -f eval_text.txt -c {ctx} -b {max(ctx, 512)} -ngl 999 2>&1 | tee /dev/stderr)",
                "ppl=$(printf '%s' \"$out\" | sed -n 's/.*Final estimate: PPL = \\([0-9.]*\\).*/\\1/p' | tail -1)",
                f'[ -n "$ppl" ] && echo "MODELER_PPL {{\\"role\\": \\"{role}\\", \\"ppl\\": $ppl, \\"runtime\\": \\"gguf\\"}}" '
                f'|| {{ echo "could not read perplexity for {role}"; exit 1; }}',
            ]
        else:
            pkgs = ["mlx-lm"] if rt == "mlx" else ["torch", "transformers", "accelerate"]
            uv = " ".join(q(x) for x in UV_PY) + " " + " ".join(f"--with {q(p)}" for p in pkgs)
            lines.append(f"{uv} python ppl.py {rt} {q(target)} {role} {ctx} eval_text.txt || exit 1")
        lines.append("")
    if runtimes["baseline"] != runtimes["candidate"]:
        notes.append(f"The original runs with {runtimes['baseline']} and the new model with {runtimes['candidate']}; "
                     "perplexities from different runtimes differ slightly even for identical weights.")
    files["quality_check.sh"] = "\n".join(lines) + "\n"
    return {"files": files, "cmd": ["bash", str(out / "quality_check.sh")], "runtimes": runtimes, "notes": notes}


def write(out_dir: str, files: dict[str, str]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (out / name).write_text(content)
    (out / "quality_check.sh").chmod(0o755)


def parse(lines: list[str]) -> dict:
    """Pull MODELER_PPL records out of job logs and compute the score."""
    res: dict = {}
    for line in lines:
        m = re.search(r"MODELER_PPL (\{.*\})", line)
        if m:
            try:
                rec = json.loads(m.group(1))
                res[rec["role"]] = rec
            except (ValueError, KeyError):
                continue
    b, c = res.get("baseline"), res.get("candidate")
    out = {"baseline_ppl": b and b["ppl"], "candidate_ppl": c and c["ppl"], "score": None}
    if b and c and c["ppl"] > 0:
        out["score"] = round(min(100.0, 100.0 * b["ppl"] / c["ppl"]), 1)
        out["ppl_increase_pct"] = round(100.0 * (c["ppl"] / b["ppl"] - 1), 1)
    return out


def results_path() -> Path:
    return app_dir() / "quality.json"


def load_results() -> dict:
    try:
        return json.loads(results_path().read_text())
    except (OSError, ValueError):
        return {}


def save_result(candidate: str, baseline: str, result: dict) -> None:
    data = load_results()
    data[str(Path(candidate).expanduser())] = {**result, "baseline": baseline, "t": time.time()}
    results_path().write_text(json.dumps(data, indent=1))
