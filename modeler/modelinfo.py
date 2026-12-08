"""What kind of model is this, and what can run it here?

Rule-based and instant (no AI call): reads config.json / GGUF metadata / file names locally, or the Hugging Face
model info and file list for a repo. The result drives the deploy engine choice, warnings before launch, and
the context the AI gets when it writes tips for a model.
"""

from __future__ import annotations

import json
from pathlib import Path

from .capacity import read_gguf_meta

# model_type values mlx-lm can load (mlx_lm/models/*.py); others may still work but are not known to.
MLX_LM_TYPES = {
    "llama", "mistral", "mixtral", "qwen", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen3_next", "gemma", "gemma2",
    "gemma3", "gemma3_text", "gemma3n", "phi", "phi3", "phi3small", "phimoe", "phixtral", "starcoder2", "cohere",
    "cohere2", "olmo", "olmo2", "olmoe", "internlm2", "internlm3", "deepseek", "deepseek_v2", "deepseek_v3", "minicpm",
    "minicpm3", "stablelm", "gpt2", "gpt_neox", "gpt_bigcode", "mamba", "mamba2", "plamo", "plamo2", "openelm",
    "exaone", "exaone4", "granite", "granitemoe", "nemotron", "nemotron_h", "dbrx", "hunyuan", "glm", "glm4",
    "glm4_moe", "ernie4_5", "ernie4_5_moe", "llama4", "mistral3", "smollm3", "gpt_oss", "bitnet", "falcon_h1", "lfm2",
    "baichuan_m1", "seed_oss", "apertus", "afmoe", "bailing_moe", "dots1", "kimi_vl", "jamba", "helium", "recurrent_gemma",
}
EMBED_TYPES = {"bert", "roberta", "xlm-roberta", "mpnet", "nomic_bert", "nomic-bert", "jina-bert", "distilbert", "e5",
               "new", "gte", "modernbert", "electra", "deberta", "deberta-v2", "camembert"}
GGUF_EMBED_ARCH = {"bert", "nomic-bert", "jina-bert-v2", "t5encoder", "modernbert"}
TASK_LABEL = {
    "chat": "Text generation / chat LLM", "embeddings": "Embedding model (sentence vectors)",
    "reranker": "Reranker (scores query-document pairs)", "vision-chat": "Vision-language model (images + text)",
    "seq2seq": "Encoder-decoder (translation / summarisation)", "speech": "Speech recognition / audio",
    "image-gen": "Image generation (diffusion)", "classifier": "Classifier", "adapter": "LoRA / PEFT adapter (needs its base model)",
    "unknown": "Unknown model type",
}
USAGE = {
    "chat": "POST /v1/chat/completions", "embeddings": "POST /v1/embeddings", "reranker": "POST /v1/rerank",
    "classifier": "POST /v1/classify", "seq2seq": "POST /v1/chat/completions", "vision-chat": "POST /v1/chat/completions",
    "speech": "POST /v1/audio/transcriptions",
}


def _classify(model_type: str, archs: list[str], *, pipeline_tag: str = "", library: str = "", files: set[str] | None = None,
              has_vision: bool = False) -> str:
    files = files or set()
    a = " ".join(archs)
    if "model_index.json" in files or library == "diffusers" or pipeline_tag in ("text-to-image", "image-to-image"):
        return "image-gen"
    if pipeline_tag in ("automatic-speech-recognition", "text-to-speech", "audio-classification") or "Whisper" in a:
        return "speech"
    if pipeline_tag in ("sentence-similarity", "feature-extraction") or library == "sentence-transformers" \
            or {"modules.json", "sentence_bert_config.json"} & files:
        return "embeddings"
    if pipeline_tag == "text-ranking" or ("ForSequenceClassification" in a and "rerank" in " ".join(files).lower()):
        return "reranker"
    if pipeline_tag in ("image-text-to-text", "visual-question-answering") or has_vision:
        return "vision-chat"
    if "ForCausalLM" in a or "LMHeadModel" in a or pipeline_tag in ("text-generation", "conversational"):
        return "chat"
    if "ForConditionalGeneration" in a:
        return "seq2seq" if model_type in ("t5", "mt5", "bart", "mbart", "marian", "pegasus", "umt5") else "vision-chat"
    if "ForSequenceClassification" in a or "ForTokenClassification" in a or pipeline_tag.endswith("classification"):
        return "classifier"
    if model_type.replace("_", "-") in EMBED_TYPES or a.endswith("Model") and "ForCausalLM" not in a and archs:
        return "embeddings"
    return "chat" if model_type in MLX_LM_TYPES else "unknown"


def _engines(task: str, model_type: str, formats: set[str], system_kind: str, gguf_arch: str = "") -> dict:
    """{engine: {"ok": True|False|None, "why": str}} for this machine. None = might work."""
    apple, cuda = system_kind == "apple", system_kind == "cuda"
    e: dict[str, dict] = {}
    has_gguf, has_weights, is_mlx = "gguf" in formats, "safetensors" in formats or "bin" in formats, "mlx" in formats

    if task == "chat":
        if not apple:
            e["mlx"] = {"ok": False, "why": "MLX needs an Apple Silicon Mac"}
        elif not (has_weights or is_mlx):
            e["mlx"] = {"ok": False, "why": "needs safetensors or MLX weights (this has only GGUF)"}
        elif model_type in MLX_LM_TYPES or is_mlx:
            e["mlx"] = {"ok": True, "why": f"mlx-lm supports '{model_type or 'this'}' models"}
        else:
            e["mlx"] = {"ok": None, "why": f"'{model_type}' is not in mlx-lm's known list - it may fail to load"}
        e["llamacpp"] = ({"ok": True, "why": "GGUF file present"} if has_gguf
                         else {"ok": False, "why": "needs a GGUF file - quantize to GGUF first (Quantize page)"})
        e["ollama"] = ({"ok": True, "why": "imports the GGUF (Ollama app must be running)"} if has_gguf
                       else {"ok": False, "why": "needs a GGUF file"})
        e["vllm"] = ({"ok": True, "why": "NVIDIA GPU detected"} if cuda and has_weights
                     else {"ok": False, "why": "vLLM needs an NVIDIA GPU - use RunPod" if not cuda else "needs safetensors weights"})
    elif task == "embeddings":
        why = "chat servers (MLX, vLLM chat, Ollama chat) cannot run embedding models"
        e["mlx"] = {"ok": False, "why": f"mlx-lm only runs text-generation models; {why}"}
        e["tasks"] = ({"ok": True, "why": "Modeler's task server (sentence-transformers) with an OpenAI /v1/embeddings API"}
                      if has_weights else {"ok": False, "why": "needs safetensors / PyTorch weights"})
        e["llamacpp"] = ({"ok": True, "why": "llama-server --embedding"} if has_gguf and (gguf_arch in GGUF_EMBED_ARCH or not gguf_arch)
                         else {"ok": False, "why": "needs a GGUF version of this embedding model"})
        e["ollama"] = {"ok": None if has_gguf else False, "why": "Ollama can embed some GGUF embedding models"}
        e["vllm"] = {"ok": None if cuda else False, "why": "vLLM --task embed (NVIDIA only)"}
    else:
        msg = {"reranker": "rerankers need a scoring server (sentence-transformers CrossEncoder), not a chat server",
               "vision-chat": "vision models need mlx-vlm (Apple) or vLLM (NVIDIA) - mlx-lm text-only server won't load images",
               "seq2seq": "encoder-decoder models are not served by mlx-lm / llama.cpp chat servers",
               "speech": "speech models run with whisper.cpp / mlx-whisper, not an LLM server",
               "image-gen": "diffusion models need diffusers / mflux / ComfyUI, not an LLM server",
               "classifier": "classifiers run with transformers pipelines, not an LLM server",
               "adapter": "this folder is a LoRA adapter, not a full model - it needs its base model"}.get(task, "unknown model type")
        for k in ("mlx", "llamacpp", "ollama"):
            e[k] = {"ok": None if task == "unknown" else False, "why": msg}
        task_why = {"reranker": "Modeler's task server: CrossEncoder with a /v1/rerank API",
                    "classifier": "Modeler's task server: transformers pipeline with /v1/classify (and chat)",
                    "seq2seq": "Modeler's task server: text2text pipeline behind /v1/chat/completions",
                    "speech": "Modeler's task server: Whisper-style /v1/audio/transcriptions (needs ffmpeg)",
                    "vision-chat": "Modeler's task server: transformers image-text-to-text behind /v1/chat/completions (slower than mlx-vlm/vLLM)"}
        if task in task_why:
            e["tasks"] = ({"ok": True if task != "vision-chat" else None, "why": task_why[task]} if has_weights
                          else {"ok": False, "why": "needs safetensors / PyTorch weights (GGUF can't be used here)"})
        if task == "vision-chat":
            e["mlx"] = {"ok": None, "why": "text-only via mlx-lm may fail; images need mlx-vlm"}
            e["vllm"] = {"ok": True if cuda else False, "why": "vLLM serves many vision models (NVIDIA)"}
            if has_gguf:
                e["llamacpp"] = {"ok": None, "why": "llama.cpp supports some vision GGUFs with an mmproj file"}
        else:
            e["vllm"] = {"ok": False, "why": msg}
    e["runpod"] = ({"ok": True, "why": "vLLM pod on an NVIDIA GPU"} if task in ("chat", "vision-chat")
                   else {"ok": None, "why": "vLLM pods are set up for chat models"} if task == "embeddings"
                   else {"ok": False, "why": "RunPod deploys here are vLLM chat servers"})
    return e


def _recommend(task: str, engines: dict) -> str | None:
    order = {"chat": ["mlx", "llamacpp", "vllm", "ollama"], "embeddings": ["tasks", "llamacpp", "vllm"],
             "vision-chat": ["vllm", "tasks", "llamacpp", "mlx"]}.get(task, ["tasks"])
    for k in order:
        if k in engines and engines[k]["ok"]:
            return k
    for k in order:  # "might work" beats nothing
        if k in engines and engines[k]["ok"] is None:
            return k
    return None


def _tips(task: str, engines: dict, info: dict) -> list[str]:
    tips = []
    if task == "embeddings":
        tips += ["This model turns text into vectors for search, RAG and similarity - it cannot chat or generate text.",
                 "Deploy it with the **Task server** engine (picked automatically), then call `POST /v1/embeddings` with `{\"input\": [\"text\"]}`.",
                 "Once it is running, press **Try** on its endpoint card (Deploy) to see similarity scores between sentences."]
    elif task == "chat":
        rec = _recommend(task, engines)
        if rec:
            tips.append(f"Recommended engine here: **{rec}**.")
        if not engines.get("mlx", {}).get("ok") and not engines.get("llamacpp", {}).get("ok"):
            tips.append("Quantize it (MLX 4-bit on a Mac, or GGUF Q4_K_M) to run it locally.")
    elif task == "reranker":
        tips += ["Rerankers score (query, document) pairs - use them after an embedding search to re-order results.",
                 "Deploy with the **Task server**, then `POST /v1/rerank` with `{\"query\": ..., \"documents\": [...]}`."]
    elif task == "vision-chat":
        tips += ["Vision-language model: the **Task server** runs it locally (send images as OpenAI `image_url` parts); "
                 "a vLLM pod on RunPod is much faster for big ones."]
    elif task == "seq2seq":
        tips.append("Encoder-decoder (T5/BART-style): the **Task server** answers each message with one generation - "
                    "it doesn't keep chat history.")
    elif task == "classifier":
        tips.append("Classifier: the **Task server** returns labels with scores via `POST /v1/classify`, or as a chat reply.")
    elif task == "speech":
        tips.append("Speech model: the **Task server** exposes `POST /v1/audio/transcriptions` (multipart `file`); install ffmpeg "
                    "(`brew install ffmpeg`) to decode audio.")
    elif task == "image-gen":
        tips.append("Diffusion models aren't served by Modeler yet - use Draw Things / DiffusionBee / mflux on a Mac, or ComfyUI.")
    elif task == "adapter":
        base = info.get("base_model")
        tips += [f"This is a LoRA / PEFT adapter{f' for **{base}**' if base else ''} - the small set of fine-tuned weights, "
                 "not a whole model. Download the base model too.",
                 "Text-LLM adapters: merge into the base with `peft` (`merge_and_unload()`), or use `mlx_lm.fuse` on a Mac, "
                 "then deploy the merged folder.",
                 "Retrieval adapters such as ColPali / ColQwen need their own library (`colpali-engine`) - see the model card."]
    elif task == "unknown":
        tips.append("Modeler could not tell what this model does - ask the AI for tips, or check the model card.")
    if info.get("weights_missing"):
        tips.insert(0, "**The weight files are not here** - only configs / index files were downloaded. Download the model "
                       "again in Discover with the **Recommended** files (safetensors shards) before deploying it.")
    if info.get("gated"):
        tips.append("Gated repo: accept the licence on huggingface.co and add your HF token in Settings.")
    return tips


def _formats(names: set[str]) -> set[str]:
    f = set()
    for n in names:
        low = n.lower()
        if low.endswith(".gguf"):
            f.add("gguf")
        elif low.endswith(".safetensors"):
            f.add("safetensors")
        elif low.endswith((".bin", ".pt", ".pth")) and "training_args" not in low:
            f.add("bin")
        elif low.endswith(".npz"):
            f.add("mlx")
    return f


def inspect_local(path: str, system_kind: str) -> dict:
    p = Path(path).expanduser()
    if not p.exists():
        raise ValueError(f"not found: {p}")
    names = {p.name} if p.is_file() else {str(x.relative_to(p)) for x in p.rglob("*") if x.is_file() and ".git" not in x.parts}
    base = {Path(n).name for n in names}
    formats = _formats(names)
    cfg: dict = {}
    cfg_path = p / "config.json" if p.is_dir() else None
    if cfg_path and cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
        except (OSError, ValueError):
            cfg = {}
    q = cfg.get("quantization")
    if isinstance(q, dict) and q.get("group_size") and "safetensors" in formats:  # mlx_lm.convert output
        formats.add("mlx")
    meta_repo = {}
    try:
        meta_repo = json.loads((p / ".modeler.json").read_text()) if p.is_dir() else {}
    except (OSError, ValueError):
        pass
    gguf_arch = ""
    model_type = str(cfg.get("model_type") or "")
    archs = list(cfg.get("architectures") or [])
    if "gguf" in formats and not cfg:
        gguf = p if p.is_file() else sorted(p.glob("*.gguf"))[0]
        try:
            gguf_arch = str(read_gguf_meta(gguf).get("general.architecture") or "")
        except (OSError, ValueError):
            pass
        model_type = gguf_arch
    adapter = {}
    if p.is_dir() and (p / "adapter_config.json").exists() and not archs:
        try:
            adapter = json.loads((p / "adapter_config.json").read_text())
        except (OSError, ValueError):
            adapter = {"peft_type": "LORA"}
    head = {}
    if p.is_dir() and (p / "modeler_head.json").exists():
        try:
            head = json.loads((p / "modeler_head.json").read_text())
        except (OSError, ValueError):
            head = {"task": "classification"}
    if adapter:
        task = "adapter"
    elif head:
        task = "classifier"
    else:
        task = (("embeddings" if gguf_arch in GGUF_EMBED_ARCH else "chat") if "gguf" in formats and not cfg else
                _classify(model_type, archs, files=base, has_vision=bool(cfg.get("vision_config"))))
    engines = _engines(task, model_type, formats, system_kind, gguf_arch)
    # a folder with config + *.index.json but no shards: the weights were never downloaded
    weights_missing = not formats and bool(cfg) and not adapter
    if weights_missing:
        for k, v in engines.items():
            if k != "runpod" and v["ok"] is not False:
                engines[k] = {"ok": False, "why": "the weight files are not downloaded (only configs / index files)"}
            elif k != "runpod":
                v["why"] = "the weight files are not downloaded (only configs / index files)"
    info = {"source": "local", "path": str(p), "repo": meta_repo.get("repo"), "name": p.name, "task": task,
            "task_label": TASK_LABEL[task], "model_type": model_type, "architectures": archs, "formats": sorted(formats),
            "engines": engines, "recommended": _recommend(task, engines), "usage": USAGE.get(task)}
    if weights_missing:
        info["weights_missing"] = True
    if adapter:
        info["base_model"] = adapter.get("base_model_name_or_path")
    if head:
        info["head"] = {k: head.get(k) for k in ("task", "labels", "pooling", "metrics", "base")}
        info["task_label"] = f"Neural-network head ({head.get('task', 'classification')}) trained in Modeler"
        info["tips"] = [f"Trained in Modeler on {head.get('base') or 'a backbone'}"
                        + (f" - labels: {', '.join(str(x) for x in (head.get('labels') or [])[:12])}" if head.get("labels") else ""),
                        "Deploy with the **Task server**; call `POST /v1/classify` with `{\"input\": [\"text\"]}` or use **Try**."]
        return info
    info["tips"] = _tips(task, engines, info)
    return info


def inspect_repo(model_info: dict, files: list[dict], config: dict | None, system_kind: str) -> dict:
    names = {f["path"] for f in files}
    base = {Path(n).name for n in names}
    formats = _formats(names)
    if "mlx" in (model_info.get("library") or "") or any("mlx" in t for t in model_info.get("tags") or []):
        formats.add("mlx")
    cfg = config or {}
    gguf_arch = str((model_info.get("gguf") or {}).get("architecture") or "")
    model_type = str(cfg.get("model_type") or gguf_arch)
    archs = list(cfg.get("architectures") or [])
    task = ("adapter" if "adapter_config.json" in base and not archs else
            _classify(model_type, archs, pipeline_tag=model_info.get("pipeline_tag") or "",
                      library=model_info.get("library") or "", files=base, has_vision=bool(cfg.get("vision_config"))))
    if not cfg and gguf_arch and task in ("unknown", "chat"):
        task = "embeddings" if gguf_arch in GGUF_EMBED_ARCH else "chat"
    engines = _engines(task, model_type, formats, system_kind, gguf_arch)
    info = {"source": "hf", "repo": model_info.get("id"), "name": (model_info.get("id") or "").split("/")[-1], "task": task,
            "task_label": TASK_LABEL[task], "model_type": model_type, "architectures": archs, "formats": sorted(formats),
            "pipeline_tag": model_info.get("pipeline_tag"), "library": model_info.get("library"),
            "gated": bool(model_info.get("gated")), "engines": engines, "recommended": _recommend(task, engines),
            "usage": USAGE.get(task)}
    info["tips"] = _tips(task, engines, info)
    return info
