"""Bridge to coding agents (Claude Code, OpenAI Codex CLI) that edit model code in place."""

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
}

PERMISSION_MODES = ("default", "acceptEdits", "plan", "bypassPermissions")


def available() -> list[dict]:
    return [
        {"id": k, "label": v["label"], "installed": bool(which(v["binary"])), "install": v["install"]}
        for k, v in AGENTS.items()
    ]


def build_command(agent: str, prompt: str, *, continue_session: bool = False, permission_mode: str = "acceptEdits") -> list[str]:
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


def transform_for(agent: str):
    return claude_transform if agent == "claude" else None
