"""Bridge to coding agents (Claude Code, OpenAI Codex CLI, Gemini CLI) that edit model code in place."""

from __future__ import annotations

import json
from pathlib import Path

from .util import which

AGENTS = {
    "claude": {
        "label": "Claude Code",
        "binary": "claude",
        "install": "npm install -g @anthropic-ai/claude-code   (then run `claude` once to sign in)",
    },
    "codex": {
        "label": "OpenAI Codex CLI",
        "binary": "codex",
        "install": "npm install -g @openai/codex   (then run `codex` once to sign in)",
    },
    "gemini": {
        "label": "Gemini CLI",
        "binary": "gemini",
        "install": "npm install -g @google/gemini-cli   (uses the Gemini API key from Settings)",
    },
}

# Modeler's permission modes (Claude Code's names) -> Gemini CLI --approval-mode.
# Headless runs can't answer approval prompts, so "default" also auto-approves edits (not shell commands).
GEMINI_APPROVAL = {"acceptEdits": "auto_edit", "default": "auto_edit", "plan": "plan", "bypassPermissions": "yolo"}

PERMISSION_MODES = ("default", "acceptEdits", "plan", "bypassPermissions")


def available() -> list[dict]:
    return [
        {"id": k, "label": v["label"], "installed": bool(which(v["binary"])), "install": v["install"]}
        for k, v in AGENTS.items()
    ]


def build_command(agent: str, prompt: str, *, continue_session: bool = False, permission_mode: str = "acceptEdits",
                  model: str = "") -> list[str]:
    if agent not in AGENTS:
        raise ValueError(f"unknown agent {agent}")
    binary = which(AGENTS[agent]["binary"])
    if not binary:
        raise FileNotFoundError(f"{AGENTS[agent]['label']} is not installed. Install: {AGENTS[agent]['install']}")
    if not prompt.strip():
        raise ValueError("prompt is empty")
    if agent == "claude":
        mode = permission_mode if permission_mode in PERMISSION_MODES else "acceptEdits"
        cmd = [binary, "-p", prompt, "--output-format", "stream-json", "--verbose", "--permission-mode", mode]
        if continue_session:
            cmd.append("--continue")
        return cmd
    if agent == "gemini":
        cmd = [binary, "-p", prompt, "--output-format", "stream-json",
               "--approval-mode", GEMINI_APPROVAL.get(permission_mode, "auto_edit")]
        if model:
            cmd += ["--model", model]
        if continue_session:
            cmd += ["--resume", "latest"]
        return cmd
    cmd = [binary, "exec", "--full-auto", "--skip-git-repo-check"]
    if continue_session:
        cmd += ["resume", "--last"]
    return cmd + [prompt]


def _short(value, limit: int = 140) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _tool_summary(name: str, inp: dict) -> str:
    for key in ("file_path", "path", "command", "pattern", "url", "description", "prompt"):
        if key in inp:
            val = inp[key]
            if key == "file_path":
                val = Path(val).name if len(str(val)) > 60 else val
            return f"{name} · {_short(val, 120)}"
    return name


def claude_transform(line: str) -> str | list[str] | None:
    """Turn Claude Code stream-json events into readable console lines."""
    line = line.strip()
    if not line:
        return None
    try:
        ev = json.loads(line)
    except ValueError:
        return line
    t = ev.get("type")
    if t == "system" and ev.get("subtype") == "init":
        return f"◆ session started · model {ev.get('model', '?')} · cwd {ev.get('cwd', '')}"
    if t == "assistant":
        out = []
        for block in (ev.get("message") or {}).get("content", []):
            if block.get("type") == "text" and block.get("text", "").strip():
                out.extend(block["text"].strip().splitlines())
            elif block.get("type") == "tool_use":
                out.append(f"⚙ {_tool_summary(block.get('name', 'tool'), block.get('input') or {})}")
        return out or None
    if t == "user":
        out = []
        for block in (ev.get("message") or {}).get("content", []):
            if isinstance(block, dict) and block.get("type") == "tool_result":
                content = block.get("content")
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                prefix = "  ✖ " if block.get("is_error") else "  ↳ "
                out.append(prefix + _short(content or "ok", 160))
        return out or None
    if t == "result":
        cost = ev.get("total_cost_usd")
        tail = f" · ${cost:.4f}" if isinstance(cost, (int, float)) else ""
        status = "✔ done" if not ev.get("is_error") else "✖ finished with error"
        return [f"{status} · {ev.get('num_turns', '?')} turns{tail}"]
    return None


def make_gemini_transform():
    """Gemini CLI stream-json (JSONL) -> readable lines. Stateful: assistant text arrives in chunks."""
    buf: list[str] = []

    def flush() -> list[str]:
        text = "".join(buf).strip()
        buf.clear()
        return text.splitlines() if text else []

    def tf(line: str) -> str | list[str] | None:
        line = line.strip()
        if not line:
            return None
        try:
            ev = json.loads(line)
        except ValueError:
            return flush() + [line]  # plain stderr/progress text
        if not isinstance(ev, dict):
            return None
        t = ev.get("type")
        if t == "message":
            if ev.get("role", "assistant") == "assistant":
                buf.append(str(ev.get("content") or ev.get("text") or ""))
                return None
            return None  # echo of our own prompt
        out = flush()
        if t == "init":
            out.append(f"◆ session started · model {ev.get('model', '?')}"
                       + (f" · session {ev.get('session_id')}" if ev.get("session_id") else ""))
        elif t == "tool_use":
            name = ev.get("tool_name") or ev.get("name") or "tool"
            args = ev.get("parameters") or ev.get("args") or ev.get("input") or {}
            out.append(f"⚙ {_tool_summary(name, args if isinstance(args, dict) else {})}")
        elif t == "tool_result":
            failed = str(ev.get("status", "")).lower() in ("error", "failed") or ev.get("error")
            body = ev.get("output") or ev.get("error") or ev.get("result") or "ok"
            out.append(("  ✖ " if failed else "  ↳ ") + _short(body, 160))
        elif t == "error":
            out.append(f"⚠ {_short(ev.get('message') or ev.get('error') or ev, 200)}")
        elif t == "result":
            ok = str(ev.get("status", "success")).lower() in ("success", "ok")
            stats = ev.get("stats") or {}
            tokens = stats.get("total_tokens") or stats.get("totalTokens")
            out.append(("✔ done" if ok else "✖ finished with error") + (f" · {tokens} tokens" if tokens else ""))
        return out or None

    return tf


def transform_for(agent: str):
    if agent == "claude":
        return claude_transform
    if agent == "gemini":
        return make_gemini_transform()
    return None
