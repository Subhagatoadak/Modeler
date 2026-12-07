"""FastAPI backend serving the UI and the JSON API (bound to 127.0.0.1, token protected)."""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, agents, capacity, deploy, distill, gemini, library, quantize, runpod, updater
from .config import Settings
from .downloader import DownloadManager, FileItem, filename_from_url, is_online
from .hf import HFClient, parse_repo
from .jobs import JobRunner
from .system_info import summary_for_llm, system_info

STATIC = Path(__file__).parent / "static"


class AppState:
    def __init__(self, settings: Settings, token: str):
        self.settings = settings
        self.token = token
        self.jobs = JobRunner()
        self.downloads = DownloadManager(settings)
        self.endpoints = deploy.EndpointRegistry(self.jobs)
        self.window = None  # pywebview window when running as a desktop app

    def hf(self) -> HFClient:
        return HFClient(self.settings.get("hf_endpoint"), self.settings.get("hf_token"))

    def system(self) -> dict:
        return system_info(self.settings.get("download_dir"))


def _err(status: int, msg: str):
    raise HTTPException(status_code=status, detail=msg)


def _resolve_spec(state: AppState, model: dict) -> capacity.ModelSpec:
    if model.get("spec"):
        fields = capacity.ModelSpec.__dataclass_fields__
        return capacity.ModelSpec(**{k: v for k, v in model["spec"].items() if k in fields})
    if model.get("path"):
        return capacity.spec_from_local(model["path"])
    if model.get("repo"):
        repo, rtype = parse_repo(model["repo"])
        hf = state.hf()
        info = hf.model_info(repo, rtype)
        cfg_text = hf.get_text(repo, "config.json", repo_type=rtype)
        if cfg_text:
            spec = capacity.spec_from_config(json.loads(cfg_text), name=repo, params=info.get("params"))
        elif info.get("params"):
            spec = capacity.ModelSpec(name=repo, params_b=round(info["params"] / 1e9, 3),
                                      source="HF metadata (architecture guessed)")
        else:
            _err(422, "could not read config.json or parameter count for this repo (gated? add an HF token)")
        g = info.get("gguf") or {}
        if g.get("context_length"):
            spec.max_context = g["context_length"]
        return spec
    _err(422, "provide a repo, a local path or a spec")


def _pick_native(kind: str) -> str | None:
    if sys.platform == "darwin":
        what = "folder" if kind == "folder" else "file"
        try:
            out = subprocess.run(["osascript", "-e", f"POSIX path of (choose {what})"],
                                 capture_output=True, text=True, timeout=300)
        except subprocess.SubprocessError:
            return None
        return out.stdout.strip().rstrip("/") or None
    for cmd in (["zenity", "--file-selection"] + (["--directory"] if kind == "folder" else []),
                ["kdialog", "--getexistingdirectory" if kind == "folder" else "--getopenfilename"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            return out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def create_app(settings: Settings | None = None, token: str | None = None) -> FastAPI:
    settings = settings or Settings()
    token = token or secrets.token_urlsafe(24)
    state = AppState(settings, token)
    app = FastAPI(title="Modeler", version=__version__)
    app.state.modeler = state

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if request.url.path.startswith("/api/") and not secrets.compare_digest(
            request.headers.get("x-modeler-token", ""), state.token
        ):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return await call_next(request)

    @app.on_event("startup")
    def _startup():
        state.downloads.start()

    @app.on_event("shutdown")
    def _shutdown():
        state.downloads.shutdown()
        state.jobs.shutdown()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text()

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # ------------------------------------------------------------ system & settings
    @app.get("/api/system")
    def get_system():
        return {**state.system(), "version": __version__}

    @app.get("/api/settings")
    def get_settings():
        out = state.settings.public()
        out["update_dir_default"] = updater.default_update_dir()
        return out

    @app.post("/api/settings")
    def post_settings(patch: dict = Body(...)):
        state.settings.update(patch)
        return get_settings()

    @app.get("/api/network")
    def network():
        return {"online": is_online()}

    @app.post("/api/pick")
    def pick(body: dict = Body(default={})):
        kind = body.get("kind", "folder")
        if state.window is not None:
            import webview

            ft = getattr(webview, "FileDialog", None)
            if kind == "folder":
                dialog = ft.FOLDER if ft else webview.FOLDER_DIALOG
            else:
                dialog = ft.OPEN if ft else webview.OPEN_DIALOG
            res = state.window.create_file_dialog(dialog)
            return {"path": (res[0] if isinstance(res, (list, tuple)) else res) if res else None}
        return {"path": _pick_native(kind)}

    @app.post("/api/reveal")
    def reveal(body: dict = Body(...)):
        p = Path(body.get("path", "")).expanduser()
        if not p.exists():
            _err(404, "path does not exist")
        if sys.platform == "darwin":
            args = ["open", "-R", str(p)] if p.is_file() else ["open", str(p)]
        else:
            args = ["xdg-open", str(p if p.is_dir() else p.parent)]
        subprocess.Popen(args)
        return {"ok": True}

    # ------------------------------------------------------------ updates
    @app.get("/api/update/check")
    def update_check():
        return updater.check(state.settings.get("update_dir"))

    @app.post("/api/update/install")
    def update_install():
        info = updater.check(state.settings.get("update_dir"))
        if not info.get("available"):
            _err(409, "no newer version in the updates folder")
        try:
            result = updater.install(info["file"])
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            _err(500, f"update failed: {exc}")

        def quit_soon():
            time.sleep(1.0)
            state.downloads.shutdown()
            state.jobs.shutdown()
            if state.window is not None:
                try:
                    state.window.destroy()
                except Exception:
                    pass
            time.sleep(1.5)
            os._exit(0)

        threading.Thread(target=quit_soon, daemon=True).start()
        return result

    # ------------------------------------------------------------ hugging face
    @app.get("/api/hf/search")
    def hf_search(q: str = "", filter: str | None = None, limit: int = 24):
        try:
            return state.hf().search(q, limit=min(limit, 60), filter_tag=filter or None)
        except httpx.HTTPError as exc:
            _err(502, f"Hugging Face unreachable: {exc}")

    @app.get("/api/hf/model")
    def hf_model(repo: str, revision: str = "main"):
        try:
            repo_id, rtype = parse_repo(repo)
            hf = state.hf()
            info = hf.model_info(repo_id, rtype) if rtype != "space" else {"id": repo_id, "repo_type": rtype}
            info["files"] = hf.list_files(repo_id, revision, rtype)
            return info
        except ValueError as exc:
            _err(422, str(exc))
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            msg = {401: "Repo not found or private - add an HF token in Settings",
                   403: "Access denied - this model is gated; accept its license on huggingface.co",
                   404: "Repository not found"}.get(code, str(exc))
            _err(code if code in (401, 403, 404) else 502, msg)
        except httpx.HTTPError as exc:
            _err(502, f"Hugging Face unreachable: {exc}")

    # ------------------------------------------------------------ downloads
    @app.get("/api/downloads")
    def list_downloads():
        return state.downloads.list()

    @app.post("/api/downloads")
    def add_download(body: dict = Body(...)):
        base = body.get("dest_dir") or state.settings.get("download_dir")
        try:
            if body.get("source") == "hf":
                repo, rtype = parse_repo(body["repo"])
                revision = body.get("revision") or "main"
                hf = state.hf()
                wanted = set(body.get("files") or [])
                listing = hf.list_files(repo, revision, rtype)
                chosen = [f for f in listing if not wanted or f["path"] in wanted]
                files = [FileItem(url=hf.resolve_url(repo, f["path"], revision, rtype), rel_path=f["path"],
                                  size=f["size"], sha256=f["sha256"]) for f in chosen]
                dest = body.get("dest_dir_exact") or str(Path(base).expanduser() / repo.split("/")[-1])
                job = state.downloads.add(repo, dest, files, source="hf", use_hf_auth=True, repo=repo)
            else:
                urls = [u.strip() for u in body.get("urls", []) if u.strip()]
                for u in urls:
                    if not u.startswith(("http://", "https://")):
                        _err(422, f"not an http(s) URL: {u}")
                names, files = set(), []
                for u in urls:
                    name = filename_from_url(u)
                    stem, i = name, 1
                    while name in names:
                        name = f"{Path(stem).stem}-{i}{Path(stem).suffix}"
                        i += 1
                    names.add(name)
                    files.append(FileItem(url=u, rel_path=name, auto_name=True))
                is_hf = bool(urls) and all(u.startswith(state.settings.get("hf_endpoint")) for u in urls)
                name = body.get("name") or (files[0].rel_path if len(files) == 1 else f"{len(files)} files")
                job = state.downloads.add(name, str(Path(base).expanduser()), files, source="url", use_hf_auth=is_hf)
            return job.to_dict()
        except (ValueError, KeyError) as exc:
            _err(422, str(exc))
        except httpx.HTTPStatusError as exc:
            _err(exc.response.status_code, f"Hugging Face error: {exc.response.text[:200]}")
        except httpx.HTTPError as exc:
            _err(502, f"Network error while listing files: {exc} - try again when online")

    @app.post("/api/downloads/{job_id}/{action}")
    def download_action(job_id: str, action: str):
        actions = {"pause": state.downloads.pause, "resume": state.downloads.resume, "cancel": state.downloads.cancel}
        try:
            actions[action](job_id)
        except KeyError:
            _err(404, "unknown job or action")
        return {"ok": True}

    @app.delete("/api/downloads/{job_id}")
    def delete_download(job_id: str, delete_files: bool = False):
        try:
            state.downloads.remove(job_id, delete_files)
        except KeyError:
            _err(404, "unknown job")
        return {"ok": True}

    # ------------------------------------------------------------ library
    @app.get("/api/library")
    def get_library():
        roots = {state.settings.get("download_dir")}
        roots |= {str(Path(j.dest_dir).parent) for j in state.downloads.jobs.values()}
        return library.scan(sorted(r for r in roots if r))

    # ------------------------------------------------------------ capacity & analysis
    @app.get("/api/gpus")
    def gpus():
        return [asdict(g) for g in capacity.load_gpus()]

    @app.post("/api/gpus/refresh")
    def gpus_refresh():
        try:
            rows = runpod.gpu_prices(state.settings.get("runpod_api_key"))
        except (runpod.RunPodError, httpx.HTTPError) as exc:
            _err(502, str(exc))
        return {"updated": capacity.save_price_overrides(rows)}

    @app.post("/api/model-spec")
    def model_spec(body: dict = Body(...)):
        try:
            return asdict(_resolve_spec(state, body))
        except (ValueError, FileNotFoundError) as exc:
            _err(422, str(exc))
        except httpx.HTTPError as exc:
            _err(502, f"Could not fetch model metadata: {exc}")

    @app.post("/api/capacity")
    def capacity_plan(body: dict = Body(...)):
        try:
            spec = _resolve_spec(state, body.get("model") or {})
        except (ValueError, FileNotFoundError) as exc:
            _err(422, str(exc))
        except httpx.HTTPError as exc:
            _err(502, f"Could not fetch model metadata: {exc}")
        usage = capacity.UsageProfile.from_dict(body.get("usage") or {})
        return capacity.plan(spec, usage, state.system())

    @app.post("/api/analyze")
    def analyze(body: dict = Body(...)):
        kind = body.get("kind", "run_here")
        key, model_name = state.settings.get("gemini_api_key"), state.settings.get("gemini_model")
        sysinfo = summary_for_llm(state.system())
        question = (body.get("question") or "").strip()
        try:
            if kind == "capacity":
                prompt = gemini.capacity_prompt(body.get("plan") or {}, sysinfo, question)
            else:
                target = body.get("model") or {}
                fit = None
                try:
                    spec = _resolve_spec(state, target)
                    usage = capacity.UsageProfile.from_dict(body.get("usage") or {})
                    fit = capacity.local_fit(spec, usage, state.system())
                except Exception:  # analysis still useful without the fit table
                    pass
                if target.get("path"):
                    context = gemini.gather_local_context(target["path"])
                elif target.get("repo"):
                    context = gemini.gather_repo_context(state.hf(), parse_repo(target["repo"])[0])
                else:
                    _err(422, "choose a model folder or repo to analyse")
                prompt = gemini.run_here_prompt(sysinfo, fit, context, question)
            text = gemini.generate(key, prompt, model_name)
        except gemini.GeminiError as exc:
            _err(400, str(exc))
        except ValueError as exc:
            _err(422, str(exc))
        return {"markdown": text, "agent_prompt": gemini.extract_agent_prompt(text), "model": model_name}

    # ------------------------------------------------------------ jobs & agents
    @app.get("/api/jobs")
    def list_jobs(kind: str | None = None):
        return state.jobs.list(kind)

    @app.get("/api/jobs/{job_id}/logs")
    def job_logs(job_id: str, since: int = 0):
        try:
            return state.jobs.logs(job_id, since)
        except KeyError:
            _err(404, "unknown job")

    @app.post("/api/jobs/{job_id}/cancel")
    def job_cancel(job_id: str):
        try:
            state.jobs.cancel(job_id)
        except KeyError:
            _err(404, "unknown job")
        return {"ok": True}

    @app.get("/api/agents")
    def list_agents():
        return agents.available()

    @app.post("/api/agents/run")
    def run_agent(body: dict = Body(...)):
        agent = body.get("agent") or state.settings.get("default_agent")
        cwd = Path(body.get("cwd") or "").expanduser()
        if not body.get("cwd") or not cwd.is_dir():
            _err(422, "choose an existing working folder")
        try:
            cmd = agents.build_command(
                agent, body.get("prompt", ""), continue_session=bool(body.get("continue")),
                permission_mode=body.get("permission_mode") or state.settings.get("claude_permission_mode"),
            )
        except (ValueError, FileNotFoundError) as exc:
            _err(422, str(exc))
        title = f"{agents.AGENTS[agent]['label']} · {cwd.name}"
        job = state.jobs.start("agent", title, cmd, cwd=str(cwd), transform=agents.transform_for(agent),
                               meta={"agent": agent, "prompt": body.get("prompt", "")[:500]})
        return job.summary()

    # ------------------------------------------------------------ quantization
    @app.get("/api/quantize/methods")
    def quant_methods():
        return quantize.METHODS

    @app.post("/api/quantize")
    def quant(body: dict = Body(...)):
        kind = state.system().get("kind", "cpu")
        try:
            source = body["source"]
            out_dir = body.get("out_dir") or str(Path(source).expanduser().parent)
            plan = quantize.build_plan(body["method"], source, out_dir, body.get("options") or {}, kind,
                                       state.settings.get("llama_cpp_dir"))
        except (ValueError, FileNotFoundError, KeyError) as exc:
            _err(422, str(exc))
        result: dict[str, Any] = {"plan": plan.__dict__}
        if body.get("run") and not plan.runnable_here and not body.get("force"):
            _err(422, plan.notes[0] if plan.notes else "not runnable on this machine")
        if body.get("write") or body.get("run"):
            result["written"] = quantize.write_plan(plan)
        if body.get("run"):
            job = state.jobs.start("quantize", f"Quantize {Path(source).name} → {body['method']}", plan.cmd,
                                   cwd=plan.out_dir, env={"HF_TOKEN": state.settings.get("hf_token") or None},
                                   meta={"output": plan.output})
            result["job"] = job.summary()
        return result

    # ------------------------------------------------------------ deploy & inference
    @app.get("/api/endpoints")
    def list_endpoints():
        return state.endpoints.list()

    @app.post("/api/endpoints")
    def add_endpoint(body: dict = Body(...)):
        try:
            ep = state.endpoints.add_custom(body.get("name", ""), body.get("base_url", ""),
                                            body.get("model", ""), body.get("api_key", ""))
        except ValueError as exc:
            _err(422, str(exc))
        return ep.public()

    @app.delete("/api/endpoints/{ep_id}")
    def stop_endpoint(ep_id: str):
        try:
            state.endpoints.stop(ep_id, state.settings.get("runpod_api_key"))
        except KeyError:
            _err(404, "unknown endpoint")
        except (runpod.RunPodError, httpx.HTTPError) as exc:
            _err(502, f"Could not terminate pod: {exc}")
        return {"ok": True}

    @app.post("/api/deploy/local")
    def deploy_local(body: dict = Body(...)):
        try:
            ep = state.endpoints.launch_local(
                body["path"], body.get("backend", "auto"), state.system().get("kind", "cpu"),
                int(body["port"]) if body.get("port") else None, int(body.get("ctx") or 8192),
            )
        except (ValueError, KeyError, RuntimeError) as exc:
            _err(422, str(exc))
        return ep.public()

    @app.post("/api/deploy/runpod")
    def deploy_runpod(body: dict = Body(...)):
        try:
            repo, _ = parse_repo(body["model"])
            ep = state.endpoints.launch_runpod(
                state.settings.get("runpod_api_key"), model=repo, gpu_type_id=body["gpu_id"],
                gpu_count=int(body.get("gpu_count", 1)), max_model_len=int(body.get("max_model_len", 8192)),
                hf_token=state.settings.get("hf_token"), cloud_type=body.get("cloud_type", "SECURE"),
                quantization=body.get("quantization") or None, price_hr=body.get("price_hr"),
                volume_gb=int(body.get("volume_gb", 100)),
            )
        except (ValueError, KeyError) as exc:
            _err(422, str(exc))
        except (runpod.RunPodError, httpx.HTTPError) as exc:
            _err(502, str(exc))
        return ep.public()

    @app.post("/api/chat")
    async def chat(body: dict = Body(...)):
        try:
            ep = state.endpoints.get(body.get("endpoint_id", ""))
        except KeyError:
            _err(404, "choose an endpoint")
        payload = {
            "model": ep.model or "default",
            "messages": body.get("messages", []),
            "temperature": float(body.get("temperature", 0.7)),
            "max_tokens": int(body.get("max_tokens", 512)),
            "stream": True,
        }
        headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}

        async def stream():
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(10, read=600)) as client:
                    async with client.stream("POST", f"{ep.base_url}/chat/completions", json=payload, headers=headers) as r:
                        if r.status_code != 200:
                            text = (await r.aread()).decode(errors="replace")[:500]
                            yield f"data: {json.dumps({'error': f'HTTP {r.status_code}: {text}'})}\n\n"
                            return
                        async for line in r.aiter_lines():
                            if line.startswith("data:"):
                                yield line + "\n\n"
            except httpx.HTTPError as exc:
                yield f"data: {json.dumps({'error': str(exc) or type(exc).__name__})}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    # ------------------------------------------------------------ distillation
    @app.post("/api/distill/compile")
    def distill_compile(body: dict = Body(...)):
        default = Path(state.settings.get("download_dir")).expanduser() / "distill-runs" / "pipeline"
        out = str(Path(body.get("out_dir") or default).expanduser())
        result = distill.compile_pipeline(body.get("pipeline") or {}, out, state.system().get("kind", "cpu"))
        if result["ok"] and (body.get("write") or body.get("run")):
            result["written"] = distill.write_files(out, result["files"])
        if result["ok"] and body.get("run"):
            job = state.jobs.start("distill", f"Distill → {Path(out).name}", ["bash", str(Path(out) / "run_pipeline.sh")],
                                   cwd=out, env={"HF_TOKEN": state.settings.get("hf_token") or None})
            result["job"] = job.summary()
        return result

    return app
