# Modeler

A desktop studio for open-weight AI models: **download → analyse → plan → quantize / distill → deploy → chat**, all in one window.

| | |
|---|---|
| **Downloader** | Hugging Face search with per-file selection, or any direct link. Live progress, speed and ETA. Pause / resume at any time; when the internet drops, jobs wait and continue by themselves; unfinished downloads resume after an app restart. SHA-256 verification for Hugging Face files. |
| **Analyze (Gemini)** | Reads a model's config and code, checks it against *your* machine and says exactly which files to change, then hands the change list to a coding agent. |
| **Capacity planner** | Answer a few usage questions (users, speed, context, requests/day, budget) and get memory sizing, a local "does it fit" table per quantization level, and ranked RunPod GPU options with $/hour and $/month. Gemini can turn it into a full plan. |
| **Code assistant** | Runs **Claude Code** or **OpenAI Codex CLI** inside the model folder with live output. |
| **Quantize** | MLX (2-8 bit), GGUF (Q2-Q8 via llama.cpp), bitsandbytes NF4/INT8, GPTQ, AWQ, FP8. Generates an editable script and runs it; GPU-only methods produce a script to run on RunPod. |
| **Distill designer** | Drag-and-drop teacher → student pipelines (logit KD, synthetic data, LoRA, eval, export, quantize) compiled to a runnable PyTorch script. |
| **Deploy** | One-click local servers (MLX, llama.cpp, vLLM, Ollama) or a vLLM pod on RunPod with a private API key. |
| **Playground** | Streaming chat against any endpoint with tokens/sec and time-to-first-token. |
| **Updater** | Checks an updates folder for a newer `Modeler-x.y.z.dmg` / `.AppImage` and installs it with one click. |

## Run from source

```bash
uv sync
uv run modeler            # native window
uv run modeler --browser  # or in your browser
```

## Build the desktop apps

**macOS (.app + .dmg)**, on a Mac:

```bash
scripts/build_macos.sh            # → dist/Modeler-<version>-arm64.dmg
scripts/build_macos.sh 0.2.0      # bump the version, then build
```

**Linux (.AppImage)**, on Linux (x86_64 or aarch64), or let GitHub Actions do it:

```bash
scripts/build_linux.sh            # → dist/Modeler-<version>-<arch>.AppImage
```

`.github/workflows/build.yml` runs the tests, builds the Linux (x86_64 + arm64) and macOS artifacts, and attaches them to a GitHub release when you push a `v*` tag.

The DMG is ad-hoc signed. That's fine on your own Mac; to give it to other people you need a Developer ID certificate and notarization.

## Shipping an update to yourself

1. Change the code.
2. `scripts/build_macos.sh 0.2.0` (any higher version).
3. The running app shows **"Modeler v0.2.0 is available"**. Click **Update & restart**.

The app looks in the folder set under **Settings → Updates** (default: this repo's `dist/`). It picks the newest `Modeler-<version>*.dmg` (or `.AppImage` on Linux) that is newer than the running version. It then quits, replaces itself and reopens. Downloads that were running pick up where they left off.

## Keys

Settings → API keys (stored in `~/.modeler/settings.json`, mode 600):

- **Hugging Face token**: gated or private models.
- **Gemini API key**: analysis and capacity plans (aistudio.google.com/apikey).
- **RunPod API key**: live GPU prices and one-click pods.

Environment variables `HF_TOKEN`, `GEMINI_API_KEY` and `RUNPOD_API_KEY` also work.

## Notes

- The UI talks to a local server bound to `127.0.0.1`. Every API call needs a per-launch random token, so other websites and apps can't drive it.
- Python tools (MLX, vLLM, llm-compressor, transformers) are fetched on demand with `uv` / `uvx`, so the app itself stays small.
- Capacity figures are first-order estimates: memory is exact arithmetic, speed assumes memory-bandwidth-bound decoding. GPU prices are approximate until refreshed with your RunPod key.

## Tests

```bash
uv run pytest -q
```

The tests use a local HTTP server only: they simulate dropped connections, servers that ignore Range requests, outages, checksum failures and app restarts. They make no cloud or RunPod calls.
