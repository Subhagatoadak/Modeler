"""Training data: a JSONL dataset library, import, row editing, and knowledge curation.

Datasets live in <download_dir>/datasets as `<name>.jsonl` (one JSON object per line) with an optional
`<name>.meta.json`. Sub-folders hold datasets made by jobs (e.g. RunPod generators): `<folder>/<file>.jsonl`.

Knowledge curation turns raw sources (files, folders, web pages) into clean training text: extract → normalise →
chunk → filter (length, quality, language, keywords) → scrub PII → de-duplicate (exact + near) → optional AI scoring.
"""

from __future__ import annotations

import csv
import hashlib
import html as htmllib
import io
import json
import random
import re
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import Callable, Iterable

import httpx

# Record normalisation shared with the generated training scripts (they run standalone, so this is source text).
DATAFMT = r'''
def detect_format(row):
    if not isinstance(row, dict):
        return "custom"
    k = set(row)
    if "messages" in k or "conversations" in k:
        return "messages"
    if {"chosen", "rejected"} <= k:
        return "preference"
    if "instruction" in k and ("output" in k or "response" in k):
        return "instruction"
    if "prompt" in k and ("completion" in k or "response" in k):
        return "prompt_completion"
    if "question" in k and "answer" in k:
        return "qa"
    if "text" in k and "label" in k:
        return "classification"
    if "text" in k:
        return "text"
    return "custom"


_ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "model": "assistant",
         "bot": "assistant", "system": "system"}


def _txt(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list):  # OpenAI content parts
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in v)
    return str(v)


def to_messages(row, fields=None):
    """Any chat-like record -> [{"role", "content"}...] ending with an assistant turn, or None."""
    f = fields or {}
    if not isinstance(row, dict):
        return None
    conv = row.get(f.get("messages") or "messages") or row.get("conversations")
    if isinstance(conv, list) and conv:
        msgs = []
        for m in conv:
            if not isinstance(m, dict):
                continue
            role = _ROLE.get(str(m.get("role") or m.get("from") or "").lower())
            content = _txt(m.get("content") if "content" in m else m.get("value"))
            if role and content.strip():
                msgs.append({"role": role, "content": content})
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        return msgs if any(m["role"] == "user" for m in msgs) else None
    p = f.get("prompt")
    r = f.get("response")
    if p and r and row.get(p) is not None and row.get(r) is not None:
        user = _txt(row[p])
        if f.get("input") and _txt(row.get(f["input"])).strip():
            user += "\n\n" + _txt(row[f["input"]])
        return [{"role": "user", "content": user}, {"role": "assistant", "content": _txt(row[r])}]
    if "instruction" in row:
        user = _txt(row["instruction"]) + (("\n\n" + _txt(row["input"])) if _txt(row.get("input")).strip() else "")
        out = row.get("output", row.get("response"))
        return [{"role": "user", "content": user}, {"role": "assistant", "content": _txt(out)}] if out is not None else None
    for a, b in (("prompt", "completion"), ("prompt", "response"), ("question", "answer"), ("input", "output"),
                 ("query", "response")):
        if a in row and b in row:
            msgs = [{"role": "user", "content": _txt(row[a])}, {"role": "assistant", "content": _txt(row[b])}]
            if row.get("system"):
                msgs.insert(0, {"role": "system", "content": _txt(row["system"])})
            return msgs
    return None


def to_text(row, fields=None):
    f = fields or {}
    key = f.get("text") or "text"
    if isinstance(row, dict) and isinstance(row.get(key), str):
        return row[key]
    msgs = to_messages(row, f)
    if msgs:
        return "\n\n".join(m["content"] for m in msgs)
    return None


def to_preference(row, fields=None):
    """-> {"prompt": messages, "chosen": str, "rejected": str} or None."""
    f = fields or {}
    c, r = row.get(f.get("chosen") or "chosen"), row.get(f.get("rejected") or "rejected")
    if c is None or r is None:
        return None
    if isinstance(c, list):  # chat-format preference data: prompt messages are the shared prefix
        cm = to_messages({"messages": c}) or []
        rm = to_messages({"messages": r}) or []
        if not cm or not rm:
            return None
        prompt = [m for m in cm[:-1]]
        return {"prompt": prompt, "chosen": cm[-1]["content"], "rejected": rm[-1]["content"]}
    p = row.get(f.get("prompt") or "prompt") or row.get("question") or row.get("instruction") or ""
    prompt = to_messages({"messages": p})[:-1] if isinstance(p, list) and to_messages({"messages": p}) else (
        p if isinstance(p, list) else [{"role": "user", "content": _txt(p)}])
    return {"prompt": prompt, "chosen": _txt(c), "rejected": _txt(r)}
'''
_ns: dict = {}
exec(DATAFMT, _ns)  # noqa: S102 - our own constant
detect_format: Callable[[dict], str] = _ns["detect_format"]
to_messages = _ns["to_messages"]
to_text = _ns["to_text"]
to_preference = _ns["to_preference"]

NAME_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,80}(/[A-Za-z0-9][\w.-]{0,80})?$")
TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".tex", ".log", ".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cpp",
            ".h", ".sql", ".sh", ".yaml", ".yml", ".toml", ".ini", ".org"}
DOC_EXT = TEXT_EXT | {".html", ".htm", ".pdf", ".docx", ".json", ".jsonl", ".csv", ".tsv", ".ipynb"}


class DatasetError(ValueError):
    pass


# ------------------------------------------------------------------ storage
def root_dir(settings) -> Path:
    p = Path(settings.get("download_dir") or "~/Models").expanduser() / "datasets"
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_name(name: str) -> str:
    n = re.sub(r"\.jsonl$", "", str(name or "").strip())
    n = re.sub(r"\s+", "-", n)
    if not NAME_RE.match(n) or ".." in n:
        raise DatasetError("use letters, numbers, - _ . for the dataset name")
    return n


def path_for(root: Path, name: str) -> Path:
    return root / f"{safe_name(name)}.jsonl"


def unique_name(root: Path, base: str) -> str:
    base = safe_name(re.sub(r"[^\w.-]+", "-", base).strip("-.") or "dataset")
    name, i = base, 2
    while path_for(root, name).exists():
        name, i = f"{base}-{i}", i + 1
    return name


def iter_rows(path: Path) -> Iterable[dict]:
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row


def read_rows(path: Path, limit: int | None = None) -> list[dict]:
    out = []
    for row in iter_rows(path):
        out.append(row)
        if limit and len(out) >= limit:
            break
    return out


def write_rows(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def append_rows(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def meta_path(path: Path) -> Path:
    return path.with_name(path.name[:-len(".jsonl")] + ".meta.json")


def load_meta(path: Path) -> dict:
    try:
        return json.loads(meta_path(path).read_text())
    except (OSError, ValueError):
        return {}


def save_meta(path: Path, **updates) -> dict:
    m = {**load_meta(path), **updates}
    meta_path(path).write_text(json.dumps(m, indent=1, default=str))
    return m


def _count_lines(path: Path) -> int:
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            n += chunk.count(b"\n")
    return n


def summary(root: Path, path: Path) -> dict:
    first = read_rows(path, 1)
    st = path.stat()
    return {"name": str(path.relative_to(root))[:-len(".jsonl")], "path": str(path), "rows": _count_lines(path),
            "size": st.st_size, "modified": st.st_mtime, "format": detect_format(first[0]) if first else "empty",
            "fields": sorted(first[0])[:12] if first else [], "meta": load_meta(path)}


def list_datasets(root: Path) -> list[dict]:
    files = [*root.glob("*.jsonl"), *root.glob("*/*.jsonl")]
    return sorted((summary(root, p) for p in files if p.is_file()), key=lambda d: -d["modified"])


def stats(path: Path, sample: int = 20000) -> dict:
    rows = read_rows(path, sample)
    fields: dict[str, int] = {}
    fmts: dict[str, int] = {}
    lengths, seen, dup = [], set(), 0
    for r in rows:
        for k in r:
            fields[k] = fields.get(k, 0) + 1
        f = detect_format(r)
        fmts[f] = fmts.get(f, 0) + 1
        t = row_text(r)
        lengths.append(len(t))
        h = hashlib.sha1(_norm_key(t).encode()).hexdigest()
        dup += h in seen
        seen.add(h)
    lengths.sort()
    pct = (lambda q: lengths[min(len(lengths) - 1, int(q * len(lengths)))] if lengths else 0)
    labels: dict[str, int] = {}
    for r in rows:
        if "label" in r and isinstance(r["label"], (str, int, bool)):
            labels[str(r["label"])] = labels.get(str(r["label"]), 0) + 1
    total_chars = sum(lengths)
    return {"rows": _count_lines(path), "sampled": len(rows), "fields": fields, "formats": fmts,
            "chars": {"avg": round(total_chars / max(1, len(rows))), "p50": pct(.5), "p95": pct(.95), "max": pct(1)},
            "est_tokens": int(total_chars / 4 * (_count_lines(path) / max(1, len(rows)))),
            "duplicates": dup, "labels": dict(sorted(labels.items(), key=lambda x: -x[1])[:50])}


def preview(path: Path, offset: int = 0, limit: int = 50, q: str = "") -> dict:
    rows, total, matched = [], 0, 0
    ql = q.lower().strip()
    for i, r in enumerate(iter_rows(path)):
        total += 1
        if ql and ql not in json.dumps(r, ensure_ascii=False).lower():
            continue
        if matched >= offset and len(rows) < limit:
            rows.append({"i": i, "row": r})
        matched += 1
    return {"rows": rows, "total": total, "matched": matched, "offset": offset}


def edit_rows(path: Path, *, update: dict[int, dict] | None = None, delete: Iterable[int] = (), add: list[dict] | None = None) -> int:
    update, delete = update or {}, set(delete)
    for r in (update or {}).values():
        if not isinstance(r, dict):
            raise DatasetError("each row must be a JSON object")
    rows = []
    for i, r in enumerate(iter_rows(path)):
        if i in delete:
            continue
        rows.append(update.get(i, r))
    for r in add or []:
        if not isinstance(r, dict):
            raise DatasetError("each row must be a JSON object")
        rows.append(r)
    return write_rows(path, rows)


# ------------------------------------------------------------------ import
def parse_records(name: str, data: bytes, text_mode: str = "lines") -> list[dict]:
    """Rows from an uploaded/local file: JSONL, JSON, CSV/TSV, or plain text (one row per line / per document)."""
    ext = Path(name).suffix.lower()
    text = data.decode("utf-8-sig", errors="replace")
    if ext in (".jsonl", ".ndjson"):
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    v = json.loads(line)
                except ValueError as exc:
                    raise DatasetError(f"{name}: line {len(rows) + 1} is not JSON ({exc})")
                rows.append(v if isinstance(v, dict) else {"text": str(v)})
        return rows
    if ext == ".json":
        try:
            v = json.loads(text)
        except ValueError as exc:
            raise DatasetError(f"{name}: not valid JSON ({exc})")
        if isinstance(v, dict):
            v = next((x for x in v.values() if isinstance(x, list)), [v])
        return [x if isinstance(x, dict) else {"text": str(x)} for x in v]
    if ext in (".csv", ".tsv"):
        reader = csv.DictReader(io.StringIO(text), delimiter="\t" if ext == ".tsv" else ",")
        return [{k: v for k, v in r.items() if k is not None} for r in reader]
    if ext == ".parquet":
        raise DatasetError("Parquet: convert to JSONL first (or load it by Hugging Face dataset name in Train)")
    if text_mode == "document":
        return [{"text": text, "source": name}]
    return [{"text": line.strip()} for line in text.splitlines() if line.strip()]


def rename_fields(rows: list[dict], mapping: dict[str, str]) -> list[dict]:
    if not mapping:
        return rows
    return [{mapping.get(k, k): v for k, v in r.items() if mapping.get(k, k)} for r in rows]


DS_SERVER = "https://datasets-server.huggingface.co"


def import_hf(repo: str, config: str = "", split: str = "", max_rows: int = 2000, token: str = "",
              log: Callable[[str], None] = lambda s: None, cancelled: Callable[[], bool] = lambda: False) -> list[dict]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(timeout=60, headers=headers) as c:
        if not config or not split:
            r = c.get(f"{DS_SERVER}/splits", params={"dataset": repo})
            if r.status_code != 200:
                raise DatasetError(f"Hugging Face could not list {repo}: HTTP {r.status_code} {r.text[:200]}")
            splits = r.json().get("splits") or []
            if not splits:
                raise DatasetError(f"{repo} has no splits the dataset viewer can read")
            pick = next((s for s in splits if (not config or s["config"] == config) and (not split or s["split"] == split)),
                        next((s for s in splits if s["split"] == "train"), splits[0]))
            config, split = pick["config"], pick["split"]
        rows: list[dict] = []
        while len(rows) < max_rows and not cancelled():
            n = min(100, max_rows - len(rows))
            r = c.get(f"{DS_SERVER}/rows", params={"dataset": repo, "config": config, "split": split,
                                                  "offset": len(rows), "length": n})
            if r.status_code == 429:
                time.sleep(3)
                continue
            if r.status_code != 200:
                raise DatasetError(f"Hugging Face rows API: HTTP {r.status_code} {r.text[:200]}")
            batch = [x["row"] for x in r.json().get("rows", [])]
            rows += batch
            log(f"  {len(rows)} rows from {repo} ({config}/{split})")
            if len(batch) < n:
                break
    return rows


# ------------------------------------------------------------------ dataset operations
def merge(paths: list[Path], out: Path, shuffle: bool = False, seed: int = 0) -> int:
    rows = [r for p in paths for r in iter_rows(p)]
    if shuffle:
        random.Random(seed).shuffle(rows)
    return write_rows(out, rows)


def split(path: Path, valid_fraction: float, seed: int = 0) -> tuple[Path, Path, int, int]:
    rows = read_rows(path)
    random.Random(seed).shuffle(rows)
    k = max(1, int(round(len(rows) * valid_fraction))) if rows else 0
    base = path.name[:-len(".jsonl")]
    train, valid = path.with_name(f"{base}-train.jsonl"), path.with_name(f"{base}-valid.jsonl")
    return train, valid, write_rows(train, rows[k:]), write_rows(valid, rows[:k])


def sample(path: Path, out: Path, n: int, seed: int = 0) -> int:
    rows = read_rows(path)
    random.Random(seed).shuffle(rows)
    return write_rows(out, rows[:n])


def convert(path: Path, out: Path, target: str, fields: dict | None = None, system: str = "") -> tuple[int, int]:
    """Rewrite rows as messages / prompt_completion / text. Returns (written, skipped)."""
    good, skipped = [], 0
    for r in iter_rows(path):
        if target == "text":
            t = to_text(r, fields)
            new = {"text": t} if t else None
        else:
            msgs = to_messages(r, fields)
            if msgs and system and msgs[0]["role"] != "system":
                msgs = [{"role": "system", "content": system}, *msgs]
            if not msgs:
                new = None
            elif target == "messages":
                new = {"messages": msgs}
            else:
                users = [m for m in msgs if m["role"] != "assistant"]
                new = {"prompt": "\n\n".join(m["content"] for m in users[-1:]), "completion": msgs[-1]["content"]}
        if new:
            good.append(new)
        else:
            skipped += 1
    return write_rows(out, good), skipped


# ------------------------------------------------------------------ text helpers
def row_text(row) -> str:
    """All human text in a record (for filters and de-duplication)."""
    if isinstance(row, str):
        return row
    if isinstance(row, dict):
        return "\n".join(row_text(v) for k, v in row.items() if k not in ("source", "id", "label", "role", "meta"))
    if isinstance(row, list):
        return "\n".join(row_text(v) for v in row)
    return ""


def map_strings(row, fn):
    if isinstance(row, str):
        return fn(row)
    if isinstance(row, dict):
        return {k: (v if k in ("source", "id", "role") else map_strings(v, fn)) for k, v in row.items()}
    if isinstance(row, list):
        return [map_strings(v, fn) for v in row]
    return row


def _norm_key(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def normalize_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).replace("\r\n", "\n").replace(" ", " ")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return "".join(ch for ch in t if ch in "\n\t" or unicodedata.category(ch)[0] != "C").strip()


_TAG_DROP = re.compile(r"<(script|style|noscript|svg|nav|footer|header|form)\b.*?</\1>", re.S | re.I)


def strip_html(t: str) -> str:
    if "<" not in t:
        return t
    t = _TAG_DROP.sub(" ", t)
    t = re.sub(r"<br\s*/?>|</(p|div|li|h[1-6]|tr|section|article)>", "\n", t, flags=re.I)
    t = re.sub(r"<li\b[^>]*>", "- ", t, flags=re.I)
    t = re.sub(r"<h([1-6])\b[^>]*>", lambda m: "\n" + "#" * int(m.group(1)) + " ", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    return htmllib.unescape(t)


PII = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    ("api_key", re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"), "[SECRET]"),
    ("card", re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[CARD]"),
    ("ip", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), "[IP]"),
    ("phone", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{3,4}[ .-]\d{3,4}(?:[ .-]\d{2,4})?(?!\w)"), "[PHONE]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[ID]"),
]


def find_pii(t: str) -> list[str]:
    return [k for k, rx, _ in PII if rx.search(t)]


def redact_pii(t: str) -> str:
    for _, rx, repl in PII:
        t = rx.sub(repl, t)
    return t


REFUSAL = re.compile(r"\b(as an ai( language model)?|i('m| am) (sorry|unable)|i cannot (help|assist|provide)|"
                     r"i can't (help|assist)|as a language model)\b", re.I)
EN_STOP = set("the be to of and a in that have it for not on with he as you do at this but his by from they we say her "
              "she or an will my one all would there their what so up out if about who get which go me is are was".split())


def quality_issues(t: str, *, min_alpha: float = 0.5, max_repetition: float = 0.3, refusals: bool = True) -> list[str]:
    issues = []
    if not t.strip():
        return ["empty"]
    letters = sum(ch.isalpha() for ch in t)
    if len(t) > 40 and letters / len(t) < min_alpha:
        issues.append("mostly symbols/numbers")
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 4 and 1 - len(set(lines)) / len(lines) > max_repetition:
        issues.append("repeated lines")
    words = t.lower().split()
    if len(words) >= 30:
        grams = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
        if 1 - len(set(grams)) / len(grams) > max_repetition:
            issues.append("repetitive text")
    if refusals and REFUSAL.search(t[:600]):
        issues.append("refusal / AI boilerplate")
    return issues


def looks_english(t: str) -> bool:
    words = re.findall(r"[a-z']+", t.lower())
    if len(words) < 8:
        return True
    return sum(w in EN_STOP for w in words) / len(words) > 0.12


def _shingles(t: str, k: int = 0) -> set[int]:
    w = _norm_key(t).split()
    k = k or (3 if len(w) < 60 else 5)  # short rows (typical training examples) need shorter shingles
    if len(w) < k:
        return {hash(" ".join(w))}
    return {hash(" ".join(w[i:i + k])) for i in range(len(w) - k + 1)}


def _minhash(sh: set[int], seeds: list[int]) -> list[int]:
    return [min(((h ^ s) * 0x9E3779B1) & 0xFFFFFFFF for h in sh) for s in seeds]


def dedupe(rows: list[dict], near: bool = True, threshold: float = 0.75) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Exact duplicates (normalised text) and near duplicates (MinHash LSH on word 5-grams)."""
    kept, dropped, seen = [], [], set()
    seeds = list(range(1, 65))
    bands, rows_per_band = 16, 4
    buckets: dict[tuple, list[int]] = {}
    sigs: list[set[int]] = []
    for r in rows:
        t = row_text(r)
        key = hashlib.sha1(_norm_key(t).encode()).hexdigest()
        if key in seen:
            dropped.append((r, "exact duplicate"))
            continue
        seen.add(key)
        if near and len(t) > 50:
            sh = _shingles(t)
            mh = _minhash(sh, seeds)
            cand = set()
            for b in range(bands):
                cand.update(buckets.get((b, tuple(mh[b * rows_per_band:(b + 1) * rows_per_band])), []))
            if any(len(sh & sigs[c]) / max(1, len(sh | sigs[c])) >= threshold for c in cand):
                dropped.append((r, "near duplicate"))
                continue
            idx = len(sigs)
            sigs.append(sh)
            for b in range(bands):
                buckets.setdefault((b, tuple(mh[b * rows_per_band:(b + 1) * rows_per_band])), []).append(idx)
        kept.append(r)
    return kept, dropped


CURATE_DEFAULTS = {
    "normalize": {},
    "strip_html": {},
    "length": {"min_chars": 20, "max_chars": 20000},
    "quality": {"min_alpha": 0.5, "max_repetition": 0.3, "refusals": True},
    "language": {"lang": "en"},
    "keywords": {"include": [], "exclude": []},
    "pii": {"mode": "redact"},  # redact | drop
    "dedupe": {"near": True, "threshold": 0.75},
}
CURATE_ORDER = ["strip_html", "normalize", "length", "quality", "language", "keywords", "pii", "dedupe"]


def curate(rows: list[dict], steps: dict, log: Callable[[str], None] = lambda s: None) -> tuple[list[dict], dict]:
    """Apply the enabled steps in a fixed, sensible order. Returns (kept rows, report)."""
    report: dict = {"input": len(rows), "steps": [], "examples": []}

    def note(step, removed, changed=0, reasons=None):
        report["steps"].append({"step": step, "removed": removed, "changed": changed, "left": len(rows), "reasons": reasons or {}})
        log(f"  {step}: removed {removed}" + (f", changed {changed}" if changed else "") + f" → {len(rows)} rows")

    def drop(pairs):
        for r, why in pairs[:3]:
            if len(report["examples"]) < 30:
                report["examples"].append({"reason": why, "text": row_text(r)[:300]})

    for step in CURATE_ORDER:
        if step not in steps:
            continue
        cfg = {**CURATE_DEFAULTS[step], **(steps.get(step) or {})}
        if step in ("strip_html", "normalize"):
            fn = strip_html if step == "strip_html" else normalize_text
            changed = 0
            new = []
            for r in rows:
                n = map_strings(r, fn)
                changed += n != r
                new.append(n)
            rows = new
            note(step, 0, changed)
            continue
        if step == "pii":
            changed, removed, keep = 0, [], []
            for r in rows:
                kinds = find_pii(row_text(r))
                if not kinds:
                    keep.append(r)
                elif cfg["mode"] == "drop":
                    removed.append((r, "PII: " + ", ".join(kinds)))
                else:
                    keep.append(map_strings(r, redact_pii))
                    changed += 1
            rows = keep
            drop(removed)
            note(step, len(removed), changed)
            continue
        if step == "dedupe":
            rows, removed = dedupe(rows, bool(cfg["near"]), float(cfg["threshold"]))
            drop(removed)
            reasons: dict[str, int] = {}
            for _, why in removed:
                reasons[why] = reasons.get(why, 0) + 1
            note(step, len(removed), reasons=reasons)
            continue
        keep, removed = [], []
        inc = [w.lower() for w in cfg.get("include") or [] if w.strip()] if step == "keywords" else []
        exc = [w.lower() for w in cfg.get("exclude") or [] if w.strip()] if step == "keywords" else []
        for r in rows:
            t = row_text(r)
            why = ""
            if step == "length":
                if len(t) < int(cfg["min_chars"]):
                    why = "too short"
                elif len(t) > int(cfg["max_chars"]):
                    why = "too long"
            elif step == "quality":
                issues = quality_issues(t, min_alpha=float(cfg["min_alpha"]), max_repetition=float(cfg["max_repetition"]),
                                        refusals=bool(cfg["refusals"]))
                why = ", ".join(issues)
            elif step == "language":
                why = "" if cfg["lang"] != "en" or looks_english(t) else "not English"
            elif step == "keywords":
                low = t.lower()
                if inc and not any(w in low for w in inc):
                    why = "missing keywords"
                elif any(w in low for w in exc):
                    why = "excluded keyword"
            (removed.append((r, why)) if why else keep.append(r))
        rows = keep
        drop(removed)
        reasons = {}
        for _, why in removed:
            reasons[why] = reasons.get(why, 0) + 1
        note(step, len(removed), reasons=reasons)
    report["output"] = len(rows)
    return rows, report


# ------------------------------------------------------------------ knowledge ingestion
def extract_text(path: Path) -> tuple[str, str]:
    """(title, text) from a document file."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise DatasetError("PDF support needs pypdf") from exc
        reader = PdfReader(str(path))
        return path.stem, "\n\n".join((p.extract_text() or "") for p in reader.pages)
    if ext == ".docx":
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8", "replace")
        xml = re.sub(r"</w:p>", "\n", xml)
        return path.stem, htmllib.unescape(re.sub(r"<[^>]+>", "", xml))
    raw = path.read_text(errors="replace")
    if ext in (".html", ".htm"):
        m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.S | re.I)
        return (htmllib.unescape(m.group(1)).strip() if m else path.stem), strip_html(raw)
    if ext == ".ipynb":
        try:
            nb = json.loads(raw)
            return path.stem, "\n\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        except ValueError:
            return path.stem, raw
    if ext in (".json", ".jsonl", ".csv", ".tsv"):
        rows = parse_records(path.name, raw.encode())
        return path.stem, "\n\n".join(row_text(r) for r in rows)
    return path.stem, raw


def fetch_url(url: str) -> tuple[str, str]:
    if not re.match(r"^https?://", url):
        raise DatasetError(f"not a web address: {url}")
    r = httpx.get(url, follow_redirects=True, timeout=30, headers={"User-Agent": "Modeler/knowledge-curation"})
    r.raise_for_status()
    ctype = r.headers.get("content-type", "")
    if "pdf" in ctype:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(r.content)
        try:
            return url, extract_text(Path(f.name))[1]
        finally:
            Path(f.name).unlink(missing_ok=True)
    m = re.search(r"<title[^>]*>(.*?)</title>", r.text, re.S | re.I)
    title = htmllib.unescape(m.group(1)).strip() if m else url
    body = re.search(r"<(main|article)\b.*?</\1>", r.text, re.S | re.I)
    return title, strip_html(body.group(0) if body else r.text)


def chunk_text(text: str, chunk_chars: int = 1500, overlap: int = 150) -> list[str]:
    """Split on headings/paragraphs, pack to ~chunk_chars, carry a little overlap for context."""
    text = normalize_text(text)
    if len(text) <= chunk_chars:
        return [text] if text else []
    paras = re.split(r"\n\s*\n|(?=\n#{1,6} )", text)
    chunks, cur = [], ""
    for p in paras:
        p = p.strip()
        if not p:
            continue
        while len(p) > chunk_chars:  # very long paragraph: cut at a sentence boundary
            cut = max(p.rfind(". ", 0, chunk_chars), p.rfind("\n", 0, chunk_chars))
            cut = cut + 1 if cut > chunk_chars // 2 else chunk_chars
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        if cur and len(cur) + len(p) + 2 > chunk_chars:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            cur = (tail + "\n\n" + p) if tail else p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


def collect_files(sources: list[str], max_files: int = 5000) -> list[Path]:
    files = []
    for s in sources:
        p = Path(s).expanduser()
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in DOC_EXT and not any(x.startswith(".") for x in f.parts):
                    files.append(f)
                    if len(files) >= max_files:
                        break
    return files


def ingest(sources: list[str], *, chunk_chars: int = 1500, overlap: int = 150, log: Callable[[str], None] = lambda s: None,
           cancelled: Callable[[], bool] = lambda: False) -> list[dict]:
    """Files, folders and URLs → [{"text", "title", "source"}] chunks."""
    urls = [s.strip() for s in sources if re.match(r"^https?://", s.strip())]
    paths = collect_files([s for s in sources if s.strip() and s.strip() not in urls])
    log(f"▶ {len(paths)} files, {len(urls)} web pages")
    rows = []
    items: list[tuple[str, Callable[[], tuple[str, str]]]] = [(str(p), (lambda p=p: extract_text(p))) for p in paths]
    items += [(u, (lambda u=u: fetch_url(u))) for u in urls]
    for i, (src, get) in enumerate(items):
        if cancelled():
            break
        try:
            title, text = get()
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the run
            log(f"  ⚠ skipped {src}: {exc}")
            continue
        parts = chunk_text(text, chunk_chars, overlap)
        rows += [{"text": c, "title": title, "source": src, "chunk": j} for j, c in enumerate(parts)]
        if i % 10 == 0 or i == len(items) - 1:
            log(f"  {i + 1}/{len(items)} sources · {len(rows)} chunks")
            log("PROGRESS " + json.dumps({"done": i + 1, "total": len(items)}))
    return rows
