# Modeler

A desktop studio for open-weight AI models: **download → analyse → plan → prepare data → train / quantize / distill → deploy → chat**, all in one window.

| | |
|---|---|
| **Downloader** | Hugging Face search with per-file selection, or any direct link. Live progress, speed and ETA. Pause / resume at any time; when the internet drops, jobs wait and continue by themselves; unfinished downloads resume after an app restart. Files over 64 MB download over several connections, each resumable on its own. Files already in your Hugging Face cache are linked instead of downloaded. Free disk space is checked before starting. SHA-256 verification for Hugging Face files. |
| **Library** | Models on disk with a disk-usage bar per drive, quality scores, and **Move to Trash**. |
| **Analyze (Gemini)** | Reads a model's config and code, checks it against *your* machine and says exactly which files to change, then hands the change list to a coding agent. |
| **Capacity planner** | Answer a few usage questions (users, speed, context, requests/day, budget) and get memory sizing, a local "does it fit" table per quantization level, and ranked RunPod GPU options with $/hour and $/month, including scale-out to several pods and a cost-as-users-grow table. Speed tests on real deployments calibrate it per GPU. Gemini can turn it into a full plan. |
| **Code assistant** | Runs **Claude Code**, **OpenAI Codex CLI** or **Gemini CLI** inside the model folder with live output. Gemini CLI uses the Gemini API key from Settings. |
| **Quantize** | MLX (2-8 bit), GGUF (Q2-Q8 via llama.cpp), bitsandbytes NF4/INT8, GPTQ, AWQ, FP8. Generates an editable script and runs it. GPU-only methods (GPTQ, AWQ, FP8, bitsandbytes) run with one click on a **RunPod NVIDIA GPU**: the result downloads back and the pod terminates itself. A **quality check** compares perplexity against the original model. |
| **Distill designer** | Drag-and-drop teacher → student pipelines (logit KD, synthetic data, LoRA, eval, export, quantize) compiled to a runnable PyTorch script. Run it on this machine or on a **RunPod GPU** (the trained student downloads back). |
| **Data Studio** | Training datasets in one place: import JSONL / JSON / CSV / TSV / text or a Hugging Face dataset, browse, search and edit rows, merge, split, sample and convert between chat, instruction, Q&A, preference, labelled-text and raw-text formats. **Knowledge curation** turns PDFs, Word files, HTML, code, notebooks and web pages into clean text chunks. **AI generation** makes synthetic data with Gemini or your own endpoint. **Code generators** are Python scripts, from templates or written by AI, that run here or on RunPod. |
| **Train** | Fine-tune LLMs with **SFT**, **DPO** or **continued pre-training** using **LoRA, QLoRA or full** training, on PyTorch (NVIDIA, Apple GPU or CPU) or **MLX** on Apple Silicon. Build **neural-network heads** (your own layers on any transformer) for classification, multi-label tagging or regression. Run on this machine or on a RunPod GPU, with live loss and metric charts. |
| **Deploy** | One-click local servers (MLX, llama.cpp, vLLM, Ollama, and a **Task server** for non-chat models) or vLLM pods on RunPod with a private API key. Add or remove replicas on a running deployment, or let autoscaling follow vLLM's queue. Finds pre-quantized AWQ/GPTQ repos when the plan says INT4. **Speed test** measures real tok/s and time to first token under load. |
| **Cost guard** | Live spend for the month, idle auto-stop per deployment (default 30 min), and a monthly budget that blocks launches and, if you choose, terminates every pod when it is used up. |
| **Playground** | Streaming chat against any endpoint with tokens/sec and time-to-first-token, or **A/B**: the same prompt to two endpoints side by side, with votes. **Expert advice** reviews the conversation, settings and speed, then suggests fixes, a better system prompt and settings you can apply with one click. |
| **Updater** | Checks an updates folder, and optionally a GitHub repo's releases, for a newer `Modeler-x.y.z.dmg` / `.AppImage`; downloads it (resumable) and installs it with one click. |

## AI help, everywhere

- **Ask AI** (bottom-right, or ⌘J): a chat assistant that sees your machine, downloads, deployments and recent jobs, and links you to the right page. It answers with Gemini, or with one of your own running endpoints if you prefer (pick it in the assistant's menu).
- **Fix with AI**: shown on failed deployments, failed jobs (quantize, distill, RunPod jobs, local servers, quality checks) and failed downloads. It reads the logs and settings and returns the likely cause plus ranked fixes, some with a one-click action: relaunch with a smaller context, a quantized repo, another GPU or backend, retry a download, or open the page to fix a key. Paid relaunches always ask first. API keys and token-like strings are removed before anything is sent.

## Will it work? (any model, not only chat LLMs)

Open a model in Discover, press **Will it work?** on a Library card, or pick it on Deploy. Modeler reads its config and files and shows:

- **What it is**: chat LLM, embedding model, reranker, classifier, T5/BART encoder-decoder, vision-language, speech, diffusion, or a LoRA adapter that needs its base model.
- **Which engine can run it here**, with a ✔ / ? / ✖ and the reason for each (MLX, llama.cpp, Ollama, vLLM, Task server, RunPod), plus whether it fits in memory.
- **How to call it** once running, and **AI tips** (Gemini or your own endpoint) on running and using it, from the model card. Tips are saved, so each model is asked about once.
- A warning when only configs / index files were downloaded and the weights are missing.

Deploy picks the right engine by itself and refuses known-bad pairs (for example an embedding model on MLX, which fails with `Model type bert not supported`), offering the engine that works or **Launch anyway**.

The **Task server** runs non-chat models on this machine behind OpenAI-style routes: `/v1/embeddings` (sentence-transformers), `/v1/rerank`, `/v1/classify`, `/v1/audio/transcriptions` (Whisper; needs ffmpeg), and `/v1/chat/completions` for T5/BART and vision models. Its packages install on first launch. Non-chat endpoints get a **Try** button (similarity matrix, ranking or labels) instead of Chat.

A deployment is only marked ready after a real test request succeeds, so a server that starts but cannot load its model shows as failed, with the reason, instead of as ready.

## Data Studio and Train

**Datasets** live as JSONL in `<downloads folder>/datasets`. The format of each one is detected automatically and shown as a badge:

| Format | Example row |
|---|---|
| chat | `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}` |
| instruction | `{"instruction", "input", "output"}` |
| Q&A | `{"question", "answer"}` |
| prompt/completion | `{"prompt", "completion"}` |
| preference | `{"prompt", "chosen", "rejected"}` |
| labelled text | `{"text", "label"}` |
| text | `{"text"}` |

Any of these can be converted to the others where that makes sense.

- **Curation** works on any dataset, with each step switchable:
  - strip HTML, normalise whitespace and Unicode;
  - length and quality filters, and an English-only check;
  - keyword include and exclude;
  - redact or drop personal data (emails, phone numbers, cards, keys);
  - exact and near-duplicate removal (MinHash);
  - optional **AI quality review**, which scores each row 1-5.

  A funnel shows how many rows each step removed, and why.
- **Knowledge curation** takes files, folders and URLs (PDF, DOCX, HTML, Markdown, code, notebooks, JSON/CSV) and chunks them by words with overlap. It then runs the same curation steps. The result is a text dataset for continued pre-training, or the input for "Q&A from documents".
- **AI generation** modes:
  - instructions;
  - Q&A grounded in your documents;
  - multi-turn conversations;
  - labelled classification examples;
  - preference pairs for DPO;
  - augmentation (paraphrases of an existing dataset);
  - a custom JSON schema.

  It expands topics first so the results are diverse, validates and de-duplicates them, and appends as it goes. **Preview** shows a few rows before a full run.
- **Code generators**: write `def generate(ctx)` and call `ctx.emit(row)`.
  - `ctx.llm()` / `ctx.llm_json()` call Gemini or your endpoint.
  - Templates cover maths word problems, Faker records, text-to-SQL, function calling and vLLM batch generation; or describe what you want and AI writes the script.
  - Scripts run with `uv` and their own packages, here or on RunPod.
- **Fine-tuning** generates an editable `train.py` (or an MLX config) plus `run_train.sh` in `<downloads folder>/training-runs/<name>`.
  - SFT masks the prompt tokens; DPO uses the adapter-disabled model as its reference.
  - A sample answer is printed after training.
  - The LoRA result is merged into a full model you can deploy, quantize or check with **Will it work?**
  - On RunPod, your library datasets are uploaded to the pod in resumable chunks. The trained model downloads back and the pod terminates.
- **Neural-network heads** stack linear, activation, dropout, LayerNorm/BatchNorm and residual-MLP layers on a pooled backbone (mean, CLS, last token or max).
  - A frozen backbone computes features once, so training takes seconds. LoRA and full backbone training are also available.
  - Class weights balance rare labels.
  - The saved model deploys on the **Task server** at `/v1/classify`.

## Appearance

Light (default) or dark, or follow macOS - in Settings → Appearance. The **Vivid** palette gives every section its own colour; Aurora, Sunset, Ocean and Forest use one colour throughout. The layout adapts down to the smallest window size instead of scrolling sideways.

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

Without extra setup the DMG is ad-hoc signed: fine on your own Mac, but other Macs show a Gatekeeper warning. To sign and notarize (needs a paid Apple Developer account):

```bash
xcrun notarytool store-credentials modeler      # once: Apple ID, team ID, app-specific password
MODELER_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" \
MODELER_NOTARY_PROFILE=modeler scripts/build_macos.sh
```

In GitHub Actions, add the repository secrets `MACOS_CERT_P12` (base64 of the .p12), `MACOS_CERT_PASSWORD`, `MODELER_SIGN_IDENTITY`, `APPLE_ID`, `APPLE_TEAM_ID` and `APPLE_APP_PASSWORD`; the macOS job then signs and notarizes. Hardened-runtime entitlements are in `packaging/entitlements.plist`.

## Shipping an update to yourself

1. Change the code.
2. `scripts/build_macos.sh 0.2.0` (any higher version).
3. The running app shows **"Modeler v0.2.0 is available"**. Click **Update & restart**.

To update from GitHub instead, set **Settings → Updates → GitHub repository** (`owner/name`). The app checks the latest release, downloads the asset for your platform into the updates folder, and then offers **Update & restart**.

The app looks in the folder set under **Settings → Updates** (default: `~/Modeler-updates`; the build script copies each DMG there). Don't use a folder inside `~/Documents`, `~/Desktop` or `~/Downloads`: macOS blocks apps from reading those unless you grant access in System Settings → Privacy & Security → Files and Folders. It picks the newest `Modeler-<version>*.dmg` (or `.AppImage` on Linux) that is newer than the running version. It then quits, replaces itself and reopens. Downloads that were running pick up where they left off.

## Keys

Settings → API keys. They are stored in the **macOS Keychain** (or the Linux Secret Service when one is running); otherwise in `~/.modeler/settings.json`, mode 600. Keys already in settings.json move to the Keychain on first launch.

- **Hugging Face token**: gated or private models.
- **Gemini API key**: analysis, capacity plans and the Gemini CLI coding agent (aistudio.google.com/apikey).
- **RunPod API key**: live GPU prices and one-click pods.

Environment variables `HF_TOKEN`, `GEMINI_API_KEY` and `RUNPOD_API_KEY` also work.

## Notes

- The UI talks to a local server bound to `127.0.0.1`. Every API call needs a per-launch random token, so other websites and apps can't drive it.
- Python tools (MLX, vLLM, llm-compressor, transformers) are fetched on demand with `uv` / `uvx`, so the app itself stays small.
- Capacity figures are first-order estimates: memory is exact arithmetic, speed assumes memory-bandwidth-bound decoding. GPU prices are approximate until refreshed with your RunPod key. A speed test plus **Calibrate planner** replaces the estimate with your measured speed for that GPU.
- RunPod jobs (quantize/distill): the pod boots a stock PyTorch CUDA image, gets the job's scripts in its environment, and serves its log and result only behind a random token over RunPod's HTTPS proxy. Each job has a **max-hours limit** after which the pod is terminated even if it hangs, and it counts toward your monthly budget. Models and datasets must come from Hugging Face (gated ones use your HF token). If the download back fails, the pod is kept until its limit so you can resume on the Downloads page. Running jobs show on the Deploy page with a link to their log.
- Spend is computed from each pod's launch price and lifetime (RunPod bills from creation to termination). Check runpod.io for exact billing.
- Quality check: perplexity on a built-in English passage, second half of each 256-token window, the same method as `llama-perplexity`. GGUF uses llama.cpp, other formats MLX (Apple) or PyTorch. Different runtimes differ slightly even for identical weights, and the app warns when they're mixed.

## Tests

```bash
uv run pytest -q
```

The tests use a local HTTP server only: they simulate dropped connections, servers that ignore Range requests, outages, checksum failures and app restarts. They make no cloud or RunPod calls (RunPod, GitHub, LLM endpoints and the keychain are all faked).
