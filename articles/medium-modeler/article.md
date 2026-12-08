# I Got Tired of 12 Browser Tabs to Ship One Model, So I Built a Studio

### Modeler: download, size, quantize, fine-tune, distill and deploy open-weight AI models, all from one desktop window

![Modeler home screen: "Good morning. Let's ship a model."](images/01-home.png)
*Modeler's home screen. Your machine, your models and every step of the pipeline, in one place.*

---

Here's the usual way to run an open-weight model in 2026.

You search Hugging Face. You guess whether a 7B model fits on your laptop. You download 15 GB over hotel Wi-Fi, and it dies at 94%. You find a GGUF converter, then a different one for MLX. You read three Reddit threads on Q4_K_M vs Q5_K_M. You rent a GPU, forget to turn it off, and pay for an idle A100 all weekend.

**None of these steps is hard. Together they're exhausting.**

So I built **Modeler**: a desktop app for macOS and Linux that turns *find → check → shrink → train → serve → chat* into one flow. Here's a tour.

---

## 1. Find a model and actually get it onto your disk

![Discover page searching Hugging Face for Qwen2.5 7B Instruct](images/02-discover2.png)
*Search Hugging Face and filter by GGUF, MLX, embeddings, speech and more. Then pick the exact files you want.*

Discover searches Hugging Face. You don't pull a whole repo: you **pick individual files**, so you can grab one GGUF quant out of twelve.

I spent the most time on the downloader, because it's where small annoyances add up:

- **Pause and resume anytime.** If the internet drops, jobs wait and continue by themselves.
- **Survives restarts.** Quit the app mid-download and it picks up where it stopped.
- **Parallel connections** for files over 64 MB, each resumable on its own.
- **No duplicate downloads.** Files already in your Hugging Face cache are linked, not downloaded again.
- **SHA-256 verification** and a free-space check *before* the download starts, not at 94%.

![Library page with disk usage bar and model cards](images/03-library.png)
*The Library shows what's on disk, how much room it takes, and lets you Move to Trash in one click.*

---

## 2. "Will it run here?" Get the answer before you download 40 GB

This is the question everyone asks, and most tools answer with a shrug.

Modeler reads the model's `config.json`, safetensors or GGUF headers and works out:

- **What the model is**: chat LLM, embedding model, reranker, classifier, encoder-decoder, vision-language, speech, diffusion, or a LoRA adapter that still needs its base model.
- **Which engine can run it on your machine**: MLX, llama.cpp, Ollama, vLLM or a built-in Task server, with ✔ / ? / ✖ and the *reason* for each.
- **Whether it fits in memory** at every quantization level.

![Memory-fit table per precision and RunPod GPU recommendations](images/04-planner-result.png)
*Every precision from BF16 down to 2-bit: memory needed, whether it fits, expected speed and quality. Then the cheapest cloud GPU that meets your target.*

### The capacity planner: from "how many users?" to "$ per month"

Answer a few plain questions (how many users, how fast, how much context, requests per day, budget) and you get:

- a **local fit table** for your exact hardware,
- **ranked RunPod GPUs** (best value, best quality, fastest) with $/hour and $/month,
- a **scale-out plan** showing what happens at 10, 100 or 2,500 concurrent users.

![Cost as users grow table](images/05-planner-result2.png)
*"What does this cost when it takes off?" answered before you spend a cent.*

The memory figures are exact arithmetic. The speed figures start as estimates, and a **real speed test** on a live deployment calibrates the planner for that GPU. After that, the numbers are measured, not guessed.

> If you only take one idea from this post: **size the model before you download it.** It saves hours and dollars.

---

## 3. Make it smaller: quantize in one click

![Quantize page with MLX, GGUF, NF4, GPTQ, AWQ and FP8 options](images/06-quantize.png)
*Six quantization methods. Badges show which run on your machine and which need an NVIDIA GPU.*

| Method | Best for | Runs |
|---|---|---|
| **MLX 2–8 bit** | Apple Silicon | Locally |
| **GGUF Q2–Q8** | llama.cpp / Ollama, everywhere | Locally |
| **bitsandbytes NF4 / INT8** | QLoRA, transformers | NVIDIA GPU |
| **GPTQ / AWQ W4A16** | vLLM serving | NVIDIA GPU |
| **FP8 dynamic** | Ada / Hopper / Blackwell | NVIDIA GPU |

No NVIDIA card? GPU-only methods run **on a RunPod GPU with one click**. The pod boots, quantizes, sends the result back to your machine and **shuts itself down**.

Then a **quality check** measures perplexity against the original, using the same method as `llama-perplexity`. You don't have to *hope* the 4-bit version still works. You get a number.

---

## 4. Distillation, drawn instead of coded

![Distill Designer node graph from dataset and teacher to student, LoRA, trainer, evaluate, export and quantize](images/07-designer.png)
*Drag nodes, connect ports, press Save & run. The graph compiles to a plain PyTorch script you can read and edit.*

Knowledge distillation teaches a small "student" model to imitate a big "teacher". It's one of the best ways to get a fast model that's good at *your* task. It's also usually 400 lines of boilerplate.

The **Distill Designer** turns it into a canvas: **Dataset → Teacher + Student → KD loss + LoRA → Trainer → Evaluate → Export → Quantize**.

It compiles to `distill.py` plus `run_pipeline.sh`. **No lock-in:** it's ordinary PyTorch + transformers, and dependencies install on demand with `uv`. Run it on your Mac or send it to a cloud GPU.

---

## 5. Your data, your model: Data Studio + Train

![Data Studio with datasets, knowledge curation, AI generation and code generators](images/08-data.png)
*Import, clean, convert or generate training data. Everything is stored as plain JSONL.*

Most fine-tuning guides skip the hardest part: **getting good data**. Data Studio covers it:

- **Import** JSONL, CSV, text or any Hugging Face dataset. The format (chat, instruction, Q&A, preference pairs, labelled text…) is **detected automatically** and can be converted to the others.
- **Curate** with switchable steps: strip HTML, filter by length and quality, redact personal data, remove near-duplicates with MinHash, and optionally let an AI score each row 1–5. A funnel shows how many rows each step removed and *why*.
- **Knowledge curation** turns PDFs, Word docs, web pages, code and notebooks into clean text chunks.
- **AI generation** creates synthetic instructions, grounded Q&A, multi-turn chats, classification examples or DPO preference pairs.
- **Code generators**: write `def generate(ctx)`, call `ctx.emit(row)`, and run it locally or on a cloud GPU.

![Train page with SFT, DPO and continued pre-training plus LoRA settings](images/09-train.png)
*SFT, DPO or continued pre-training, with LoRA, QLoRA or full fine-tuning. Pick "Quick test", "Balanced" or "Thorough" and go.*

Training runs on **PyTorch** (NVIDIA, Apple GPU or CPU) or **MLX** on Apple Silicon, here or on RunPod, with **live loss charts**. The LoRA is merged into a full model you can quantize and deploy right away.

There's also a mode I haven't seen elsewhere: **neural-network heads**. Stack your own layers (linear, dropout, LayerNorm, residual MLP) on top of any transformer for classification or regression. With a frozen backbone, training takes **seconds**, and the result deploys as a `/v1/classify` endpoint.

---

## 6. Ship it: one-click deploy, with a cost guard

![Deploy page with Run locally and Deploy on RunPod panels](images/10-deploy.png)
*Left: an OpenAI-compatible server on your own machine. Right: a vLLM pod in the cloud with a private API key.*

**Locally**, Modeler starts an OpenAI-compatible server with MLX, llama.cpp, Ollama or vLLM, and **chooses the engine for you**. It refuses known-bad pairs (an embedding model on MLX, say) and suggests the one that works.

Not every model is a chatbot. The **Task server** runs embedding models, rerankers, classifiers and Whisper behind familiar OpenAI-style routes like `/v1/embeddings` and `/v1/audio/transcriptions`.

**In the cloud**, you get a vLLM pod on RunPod with a private API key, extra replicas, and autoscaling that follows vLLM's queue.

A deployment is only marked **ready after a real test request succeeds**. "The server started" and "the model works" are different things.

### The feature that saves real money

The **cost guard** shows live spend for the month, stops each deployment after it has been idle (30 minutes by default), and enforces a **monthly budget** that blocks new launches and can shut down every pod when the budget runs out.

No more surprise GPU bills.

---

## 7. AI help where things go wrong

Two assistants are built in:

- **Ask AI** (⌘J) sees your machine, downloads, deployments and recent jobs, and links you to the right page.
- **Fix with AI** appears on every failed job, download or deployment. It reads the logs and returns the likely cause plus ranked fixes, many of them **one-click**: relaunch with a smaller context, try a quantized repo, switch GPU or backend. Paid relaunches always ask first. API keys and tokens are removed before anything is sent.

There's also a **Code Assistant** that runs **Claude Code, OpenAI Codex CLI or Gemini CLI** inside a model's folder, for when the model's own code needs patching to run on your hardware.

Then the **Playground** lets you chat with any endpoint and see **tokens/sec and time-to-first-token** live, or run an **A/B test** of two endpoints side by side. **Expert advice** reviews a conversation and suggests a better system prompt and settings you can apply with one click.

---

## Under the hood (for the curious)

- **Python + FastAPI** backend with a lightweight **vanilla JS** UI in a native window via `pywebview`. It runs in your browser too.
- Heavy ML tools (MLX, vLLM, llm-compressor, transformers) are **fetched on demand with `uv`**, so the app itself stays small.
- **Security:** the local server binds to `127.0.0.1` and needs a random token on every launch, so other websites can't drive it. API keys live in the **macOS Keychain** or Linux Secret Service.
- **Self-updating** `.dmg` and `.AppImage` builds through GitHub Releases.
- The test suite simulates dropped connections, servers that ignore Range requests, outages, checksum failures and app restarts, **with no real cloud calls**.

---

## Try it

```bash
git clone <repo-url>
cd Modeler
uv sync
uv run modeler            # native window
uv run modeler --browser  # or in your browser
```

Or grab the macOS `.dmg` / Linux `.AppImage` from the Releases page.

---

## The point

Open-weight models are now good enough for real products. What holds people back isn't the models. It's the **plumbing** between "I found a model" and "my users are talking to it."

Modeler is my attempt to make that plumbing boring, so you can spend your time on the interesting part.

**If this was useful, 👏 and follow for more on running AI models locally and cheaply. I'd love to hear in the comments which step of the pipeline hurts most for you.**

---

*Tags: Machine Learning · LLM · Open Source · Artificial Intelligence · MLOps*
