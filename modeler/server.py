"""FastAPI backend serving the UI and the JSON API (bound to 127.0.0.1, token protected)."""

from __future__ import annotations

import json
import math
import os
import re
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

from . import __version__, agents, bench, capacity, cloudrun, deploy, distill, gemini, helper, modelinfo, library, quality, quantize, runpod, updater
from . import datasets as dsets, synth, training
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
        self.bench = bench.BenchRunner()
        self.cloud = cloudrun.CloudRunner(self.endpoints, self.jobs, self.downloads, settings)
        self.window = None  # pywebview window when running as a desktop app

    def hf(self) -> HFClient:
        return HFClient(self.settings.get("hf_endpoint"), self.settings.get("hf_token"))

    def system(self) -> dict:
        return system_info(self.settings.get("download_dir"))

    def system_summary(self) -> dict:
        return summary_for_llm(self.system())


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
        state.endpoints.start_monitor(state.settings)
        state.cloud.resume()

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
        info = updater.check(state.settings.get("update_dir"))
        repo = state.settings.get("update_github_repo")
        if repo:
            remote = updater.check_github(repo)
            newest_local = updater.parse_version(info["latest"]) if info.get("latest") else (0,)
            if remote.get("available") and updater.parse_version(remote["latest"]) > newest_local:
                remote["downloading"] = next((j["id"] for j in state.downloads.list()
                                              if j["name"] == remote["file_name"] and j["status"] not in ("cancelled",)), None)
                info["remote"] = remote
            elif remote.get("error"):
                info["remote_error"] = remote["error"]
        return info

    @app.post("/api/update/download")
    def update_download():
        repo = state.settings.get("update_github_repo")
        remote = updater.check_github(repo) if repo else {"error": "no GitHub repository configured"}
        if not remote.get("available"):
            _err(409, remote.get("error") or "already up to date")
        folder = Path(state.settings.get("update_dir") or updater.default_update_dir()).expanduser()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            job = state.downloads.add(remote["file_name"], str(folder),
                                      [FileItem(url=remote["url"], rel_path=remote["file_name"], size=remote.get("size"))])
        except (OSError, ValueError) as exc:
            _err(422, str(exc))
        return {"job": job.to_dict(), "folder": str(folder)}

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

    @app.get("/api/hf/quantized")
    def hf_quantized(repo: str):
        try:
            repo_id, _ = parse_repo(repo)
            return state.hf().find_quantized(repo_id)
        except ValueError as exc:
            _err(422, str(exc))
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

    def _library_roots() -> list[str]:
        roots = {state.settings.get("download_dir")}
        roots |= {str(Path(j.dest_dir).parent) for j in state.downloads.jobs.values()}
        return sorted(r for r in roots if r)

    @app.get("/api/library/disk")
    def library_disk():
        roots = _library_roots()
        models = library.scan(roots)
        scores = quality.load_results()
        return {"drives": library.disk_usage(roots, models),
                "models_bytes": sum(m["size"] for m in models), "count": len(models),
                "quality": {m["path"]: scores[m["path"]] for m in models if m["path"] in scores}}

    @app.post("/api/library/trash")
    def library_trash(body: dict = Body(...)):
        path = str(Path(body.get("path", "")).expanduser())
        if path not in {m["path"] for m in library.scan(_library_roots())}:
            _err(422, "only models listed in your Library can be removed")
        busy = [j for j in state.downloads.jobs.values() if j.dest_dir == path and j.status in
                ("downloading", "waiting_network", "verifying", "queued")]
        if busy:
            _err(409, "this model is still downloading - pause or cancel the download first")
        try:
            where = library.move_to_trash(path)
        except (OSError, subprocess.SubprocessError) as exc:
            _err(500, f"could not move to the Trash: {exc}")
        return {"ok": True, "trash": where}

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
        return capacity.plan(spec, usage, state.system(), calibration=bench.factors())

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
                model=state.settings.get("gemini_cli_model") if agent == "gemini" else "",
            )
        except (ValueError, FileNotFoundError) as exc:
            _err(422, str(exc))
        env = None
        if agent == "gemini":
            key = state.settings.get("gemini_api_key")
            if not key and not (Path.home() / ".gemini").is_dir():
                _err(422, "Gemini CLI needs a Gemini API key - add it in Settings (or run `gemini` once to sign in with Google)")
            env = {"GEMINI_API_KEY": key or None}
        title = f"{agents.AGENTS[agent]['label']} · {cwd.name}"
        job = state.jobs.start("agent", title, cmd, cwd=str(cwd), transform=agents.transform_for(agent), env=env,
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

    @app.get("/api/costs")
    def costs():
        budget = float(state.settings.get("monthly_budget") or 0)
        return {**state.endpoints.budget_status(budget), "events": state.endpoints.events[-20:],
                "auto_stop": state.settings.get("budget_auto_stop"), "idle_default": state.settings.get("idle_stop_minutes"),
                "jobs": [{"job_id": e.job_id, "title": e.launch.get("title", e.name), "price_hr": e.price_hr,
                          "created": e.created, "max_hours": e.launch.get("max_hours"), "status": e.status}
                         for e in state.endpoints.job_pods()]}

    def _ep(ep_id: str) -> deploy.Endpoint:
        try:
            return state.endpoints.get(ep_id)
        except KeyError:
            _err(404, "unknown endpoint")

    @app.post("/api/endpoints/{ep_id}/scale")
    def scale_endpoint(ep_id: str, body: dict = Body(...)):
        _ep(ep_id)
        try:
            ep = state.endpoints.scale(ep_id, int(body.get("replicas", 1)), state.settings.get("runpod_api_key"),
                                       state.settings.get("hf_token"), float(state.settings.get("monthly_budget") or 0))
        except (ValueError, deploy.BudgetError) as exc:
            _err(409, str(exc))
        except (runpod.RunPodError, httpx.HTTPError) as exc:
            _err(502, str(exc))
        return ep.public()

    @app.post("/api/endpoints/{ep_id}/autoscale")
    def autoscale_endpoint(ep_id: str, body: dict = Body(...)):
        ep = _ep(ep_id)
        if ep.kind == "runpod" and body.get("enabled"):
            try:
                ep = state.endpoints.ensure_group(ep_id)
            except ValueError as exc:
                _err(409, str(exc))
        if ep.kind != "group":
            _err(409, "autoscaling works for RunPod deployments")
        lo = max(1, int(body.get("min", 1)))
        hi = max(lo, min(deploy.MAX_REPLICAS, int(body.get("max", 4))))
        ep.autoscale.update(enabled=bool(body.get("enabled")), min=lo, max=hi, target=max(1, int(body.get("target", 16))))
        state.endpoints._save()
        return ep.public()

    @app.post("/api/endpoints/{ep_id}/idle")
    def idle_endpoint(ep_id: str, body: dict = Body(...)):
        ep = _ep(ep_id)
        ep.idle_stop_min = max(0, int(body.get("minutes", 0)))
        state.endpoints._save()
        return ep.public()

    def _bench_prediction(ep: deploy.Endpoint, users: int, prompt_tokens: int, max_tokens: int) -> dict | None:
        if ep.kind in ("runpod", "group"):
            launch = ep.launch or (state.endpoints.endpoints[ep.group].launch if ep.group in state.endpoints.endpoints else {})
            if not launch:
                return None
            hw = bench.gpu_hardware(launch["gpu_type_id"], launch["gpu_count"])
            if not hw:
                return None
            key, hardware = hw
            precision = bench.QUANT_PRECISION.get(launch.get("quantization"), "bf16")
            repo = launch["model"]
            cfg = state.hf().get_text(repo, "config.json")
            if not cfg:
                return None
            # pre-quantized repos report packed parameter counts: estimate from the architecture instead
            params = None if precision == "int4" else state.hf().model_info(repo).get("params")
            spec = capacity.spec_from_config(json.loads(cfg), name=repo, params=params)
            replicas = max(1, len(state.endpoints.members_of(ep)) if ep.kind == "group" else 1)
            per = math.ceil(users / replicas)
            label = f"{launch['gpu_count']}× {launch['gpu_type_id']}"
        elif ep.kind == "local" and ep.source_path:
            acc = (state.system().get("accelerator") or {})
            hardware = {"bandwidth_gbs": acc.get("bandwidth_gbs", 50), "tflops": acc.get("tflops", 1)}
            spec = capacity.spec_from_local(ep.source_path)
            precision = "native" if spec.disk_bytes else "bf16"
            key, per, label = "local", users, acc.get("name") or "this computer"
        else:
            return None
        pred = bench.predict(spec, hardware, precision, per, prompt_tokens, max_tokens)
        factor = bench.factors().get(key, 1.0)
        return {"key": key, "hardware": label, "precision": precision, "users_per_replica": per,
                "per_user_tps": pred["per_user_tps"], "ttft_s": pred["ttft_s"],
                "calibrated_tps": pred["per_user_tps"] * factor, "factor": factor}

    @app.post("/api/endpoints/{ep_id}/bench")
    def bench_endpoint(ep_id: str, body: dict = Body(default={})):
        ep = _ep(ep_id)
        users = max(1, min(256, int(body.get("users", 4))))
        rounds = max(1, min(10, int(body.get("rounds", 2))))
        prompt_tokens = max(16, min(32000, int(body.get("prompt_tokens", 512))))
        max_tokens = max(16, min(4096, int(body.get("max_tokens", 256))))

        def target():
            r = state.endpoints.route(ep_id)
            return r.base_url, r.api_key, r.model

        run = state.bench.start(ep.name, target, users, rounds, prompt_tokens, max_tokens,
                                prediction=lambda: _bench_prediction(ep, users, prompt_tokens, max_tokens),
                                meta={"endpoint": ep_id})
        return run

    @app.get("/api/bench/{run_id}")
    def bench_get(run_id: str):
        try:
            return state.bench.get(run_id)
        except KeyError:
            _err(404, "unknown load test")

    @app.get("/api/calibration")
    def calibration_get():
        return bench.load_calibration()

    @app.post("/api/calibration")
    def calibration_save(body: dict = Body(...)):
        try:
            run = state.bench.get(body.get("run_id", ""))
        except KeyError:
            _err(404, "unknown load test")
        pred, res = run.get("prediction") or {}, run.get("result") or {}
        if not pred.get("per_user_tps") or not res.get("per_user_tps"):
            _err(422, "this test has no prediction to compare with (custom endpoints can't be calibrated)")
        return bench.save_calibration(pred["key"], res["per_user_tps"], pred["per_user_tps"],
                                      note=f"{run['label']}: {res['users']} users")

    @app.delete("/api/calibration")
    def calibration_reset(key: str | None = None):
        bench.reset_calibration(key)
        return {"ok": True}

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
                int(body["port"]) if body.get("port") else None, int(body.get("ctx") or 8192), force=bool(body.get("force")),
            )
        except deploy.IncompatibleModel as exc:
            raise HTTPException(409, detail={"msg": str(exc), "suggested": exc.suggested, "code": "incompatible"})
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
                volume_gb=int(body.get("volume_gb", 100)), replicas=int(body.get("replicas", 1)),
                idle_stop_min=int(body["idle_stop_min"]) if body.get("idle_stop_min") is not None
                else int(state.settings.get("idle_stop_minutes") or 0),
                budget=float(state.settings.get("monthly_budget") or 0), expected=body.get("expected") or None,
            )
        except deploy.BudgetError as exc:
            _err(409, str(exc))
        except (ValueError, KeyError) as exc:
            _err(422, str(exc))
        except (runpod.RunPodError, httpx.HTTPError) as exc:
            _err(502, str(exc))
        return ep.public()

    @app.post("/api/chat")
    async def chat(body: dict = Body(...)):
        try:
            ep = state.endpoints.route(body.get("endpoint_id", ""))
        except KeyError:
            _err(404, "choose an endpoint")
        except RuntimeError as exc:
            _err(503, str(exc))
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

    # ------------------------------------------------------------ model insight: will it work here, and how to use it
    def _insight(body: dict) -> dict:
        kind = state.system().get("kind", "cpu")
        if body.get("path"):
            info = modelinfo.inspect_local(body["path"], kind)
        elif body.get("repo"):
            repo, _ = parse_repo(body["repo"])
            hf = state.hf()
            mi = hf.model_info(repo)
            files = hf.list_files(repo)
            cfg_text = hf.get_text(repo, "config.json") if any(f["path"] == "config.json" for f in files) else None
            info = modelinfo.inspect_repo(mi, files, json.loads(cfg_text) if cfg_text else None, kind)
        else:
            raise ValueError("choose a model")
        if info["task"] in ("chat", "vision-chat"):
            try:  # memory fit (LLMs only - the capacity model is about decoder weights + KV cache)
                spec = _resolve_spec(state, {"path": body["path"]} if body.get("path") else {"repo": info["repo"]})
                fit = capacity.local_fit(spec, capacity.UsageProfile.from_dict({}), state.system())
                rec = fit.get("recommended") or {}
                info["params_b"] = spec.params_b
                info["fit"] = {"fits": bool(rec), "precision": rec.get("label"), "need_gb": rec.get("need_gb"),
                               "tps": rec.get("tps"), "usable_gb": fit.get("usable_gb"), "verdict": fit.get("verdict")}
            except Exception:  # noqa: BLE001 - the insight is still useful without it
                pass
        return info

    @app.post("/api/model/insight")
    def model_insight(body: dict = Body(...)):
        try:
            return _insight(body)
        except (ValueError, FileNotFoundError) as exc:
            _err(422, str(exc))
        except httpx.HTTPError as exc:
            _err(502, f"Could not read the model from Hugging Face: {exc}")

    @app.post("/api/model/tips")
    def model_tips(body: dict = Body(...)):
        key = f"{body.get('path') or body.get('repo')}|{state.system().get('kind')}|{__version__}"
        cache = helper.load_tips()
        if key in cache and not body.get("refresh"):
            return {**cache[key], "cached": True}
        try:
            info = _insight(body)
            readme = ""
            if body.get("path"):
                rp = Path(body["path"]).expanduser() / "README.md"
                readme = rp.read_text(errors="replace")[:6000] if rp.is_file() else ""
            elif info.get("repo"):
                readme = state.hf().get_text(info["repo"], "README.md", limit=6000) or ""
            res = helper.model_tips(state, info, readme, body.get("provider"))
        except helper.HelperError as exc:
            _err(400, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            _err(422, str(exc))
        except httpx.HTTPError as exc:
            _err(502, f"Could not read the model: {exc}")
        cache[key] = res
        helper.save_tips(cache)
        return res

    @app.post("/api/endpoints/{ep_id}/try")
    def endpoint_try(ep_id: str, body: dict = Body(...)):
        """Call a non-chat route (embeddings / rerank / classify) of an endpoint from the UI."""
        route = body.get("route")
        if route not in ("embeddings", "rerank", "classify"):
            _err(422, "unsupported route")
        try:
            ep = state.endpoints.route(ep_id)
        except (KeyError, RuntimeError) as exc:
            _err(404, str(exc))
        headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
        payload = {**(body.get("payload") or {}), "model": ep.model or "default"}
        try:
            r = httpx.post(f"{ep.base_url}/{route}", json=payload, headers=headers, timeout=120)
        except httpx.HTTPError as exc:
            _err(502, f"{ep.name} did not answer: {exc}")
        if r.status_code != 200:
            _err(502, f"{ep.name}: HTTP {r.status_code} {r.text[:300]}")
        return r.json()

    # ------------------------------------------------------------ AI helper (chatbot + Fix with AI)
    @app.get("/api/helper/providers")
    def helper_providers():
        provs = helper.providers(state)
        try:
            active = helper.resolve(state, None)
        except helper.HelperError:
            active = None
        return {"providers": provs, "selected": state.settings.get("helper_provider"), "active": active}

    @app.post("/api/helper/diagnose")
    def helper_diagnose(body: dict = Body(...)):
        try:
            return helper.diagnose(state, body.get("kind", ""), body.get("id", ""), body.get("provider"), body.get("note", ""))
        except helper.HelperError as exc:
            _err(400, str(exc))

    @app.post("/api/helper/chat")
    def helper_chat(body: dict = Body(...)):
        messages = [{"role": m.get("role"), "content": str(m.get("content", ""))[:8000]}
                    for m in (body.get("messages") or [])[-30:] if m.get("role") in ("user", "assistant")]
        if not messages or messages[-1]["role"] != "user":
            _err(422, "send a message")
        try:
            provider = helper.resolve(state, body.get("provider"))
        except helper.HelperError as exc:
            _err(400, str(exc))
        system = helper.chat_system(state, body.get("page", ""), body.get("focus"))

        def events():
            yield f"data: {json.dumps({'provider': provider})}\n\n"
            try:
                for piece in helper.stream(state, provider, system, messages):
                    yield f"data: {json.dumps({'t': piece})}\n\n"
            except helper.HelperError as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/api/helper/advice")
    def helper_advice(body: dict = Body(...)):
        """Expert advice on a Playground session (streams like /api/helper/chat)."""
        try:
            messages = helper.advice_context(state, body)
            provider = helper.resolve(state, body.get("provider"))
        except helper.HelperError as exc:
            _err(400, str(exc))
        system = helper.ADVICE_SYSTEM.format(guide=helper.APP_GUIDE)

        def events():
            yield f"data: {json.dumps({'provider': provider})}\n\n"
            try:
                for piece in helper.stream(state, provider, system, messages):
                    yield f"data: {json.dumps({'t': piece})}\n\n"
            except helper.HelperError as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/api/endpoints/{ep_id}/relaunch")
    def endpoint_relaunch(ep_id: str, body: dict = Body(...)):
        ep = _ep(ep_id)
        profile = "endpoint_local" if ep.kind == "local" else "endpoint_runpod"
        action = helper.validate_action({"type": "relaunch", "changes": body.get("changes") or {}}, profile)
        if not action:
            _err(422, "nothing valid to change")
        changes = action["changes"]
        gpu_price = None
        if changes.get("gpu_id"):
            g = next((g for g in capacity.load_gpus() if g.id == changes["gpu_id"]), None)
            gpu_price = g.price_hr if g else None
        try:
            new = state.endpoints.relaunch(
                ep_id, changes, runpod_key=state.settings.get("runpod_api_key"), hf_token=state.settings.get("hf_token"),
                system_kind=state.system().get("kind", "cpu"), budget=float(state.settings.get("monthly_budget") or 0),
                gpu_price=gpu_price)
        except deploy.BudgetError as exc:
            _err(409, str(exc))
        except (ValueError, KeyError, RuntimeError) as exc:
            _err(422, str(exc))
        except (runpod.RunPodError, httpx.HTTPError) as exc:
            _err(502, str(exc))
        return new.public()

    # ------------------------------------------------------------ quality check
    @app.post("/api/quality")
    def quality_run(body: dict = Body(...)):
        baseline, candidate = body.get("baseline", ""), body.get("candidate", "")
        if not baseline or not candidate:
            _err(422, "choose the original model and the new one")
        out = str(Path(body.get("out_dir") or (Path(candidate).expanduser().parent / ".modeler-quality" /
                                                 Path(candidate).name)).expanduser())
        try:
            plan = quality.build(baseline, candidate, out, state.system().get("kind", "cpu"), body.get("text_path") or None)
            quality.write(out, plan["files"])
        except (ValueError, OSError) as exc:
            _err(422, str(exc))

        def done(job):
            res = quality.parse(job.lines)
            if res.get("score") is not None:
                quality.save_result(candidate, baseline, res)

        job = state.jobs.start("quality", f"Quality · {Path(candidate).name} vs {Path(baseline).name}", plan["cmd"],
                               cwd=out, env={"HF_TOKEN": state.settings.get("hf_token") or None},
                               meta={"baseline": baseline, "candidate": candidate}, on_exit=done)
        return {"job": job.summary(), "notes": plan["notes"], "runtimes": plan["runtimes"], "out_dir": out}

    @app.get("/api/quality/{job_id}")
    def quality_result(job_id: str):
        try:
            job = state.jobs.get(job_id)
        except KeyError:
            _err(404, "unknown job")
        return {**quality.parse(job.lines), "status": job.status}

    @app.get("/api/quality")
    def quality_all():
        return quality.load_results()

    # ------------------------------------------------------------ RunPod batch jobs (GPU quantization, distillation)
    def _cloud_params_b(body: dict) -> float:
        if body.get("params_b"):
            return float(body["params_b"])
        try:
            return _resolve_spec(state, {"repo": body["repo"]}).params_b
        except Exception:  # noqa: BLE001 - the estimate is only a hint
            return 7.0

    @app.post("/api/cloudrun/suggest")
    def cloudrun_suggest(body: dict = Body(...)):
        kind = body.get("kind", "quantize")
        if kind == "distill":
            _, _, cfg = distill.validate(body.get("pipeline") or {})
            sizes = {}
            for role in ("teacher", "student"):
                m = (cfg.get(role) or {}).get("model")
                if m and cloudrun.is_repo_id(m) and not (role == "teacher" and cfg[role].get("source") == "endpoint"):
                    sizes[role] = _cloud_params_b({"repo": m})
            params = sizes.get("student", 1.0)
            est = cloudrun.estimate(kind, params, "lora" if "lora" in cfg else "", teacher_b=sizes.get("teacher", 0.0))
            params += sizes.get("teacher", 0.0)
        elif kind in ("finetune", "head"):
            cfg = body.get("config") or {}
            base = str(cfg.get("base") or "")
            params = _cloud_params_b({"repo": base}) if cloudrun.is_repo_id(base) else float(body.get("params_b") or 1.0)
            method = cfg.get("method", "lora") if kind == "finetune" else cfg.get("backbone_mode", "frozen")
            est = cloudrun.estimate(kind if kind == "head" else "distill", params, method)
            if kind == "finetune" and cfg.get("objective") == "dpo" and method == "full":
                est["vram_gb"] = int(est["vram_gb"] * 1.5)
        elif kind == "generate":
            model = str((body.get("params") or {}).get("model") or "")
            params = _cloud_params_b({"repo": model}) if cloudrun.is_repo_id(model) else 1.0
            est = cloudrun.estimate("generate", params)
        else:
            params = _cloud_params_b(body)
            est = cloudrun.estimate(kind, params, body.get("method", ""))
        options = []
        for g in capacity.load_gpus():
            for n in ((1,) if kind in ("distill", "finetune", "head", "generate") else (1, 2, 4)):
                if g.vram_gb * n >= est["vram_gb"]:
                    options.append({"gpu_id": g.id, "name": g.name, "count": n, "vram_gb": g.vram_gb * n,
                                    "price_hr": round(g.price_hr * n, 3),
                                    "community_price_hr": round(g.community_price_hr * n, 3) if g.community_price_hr else None,
                                    "est_cost": round(g.price_hr * n * est["hours"], 2)})
                    break
        options.sort(key=lambda o: o["price_hr"])
        return {"params_b": round(params, 2), **est, "options": options[:8],
                "has_key": bool(state.settings.get("runpod_api_key")),
                "dest": str(Path(state.settings.get("download_dir")).expanduser())}

    def _cloud_launch(spec: dict, body: dict):
        try:
            job = state.cloud.launch(
                spec, gpu_type_id=body["gpu_id"], gpu_count=int(body.get("gpu_count", 1)),
                cloud_type=body.get("cloud_type", "SECURE"), max_hours=float(body.get("max_hours", 4)),
                price_hr=float(body["price_hr"]) if body.get("price_hr") else None,
                dest=body.get("out_dir") or state.settings.get("download_dir"), volume_gb=int(body.get("volume_gb", 100)))
        except deploy.BudgetError as exc:
            _err(409, str(exc))
        except (cloudrun.CloudRunError, ValueError, KeyError) as exc:
            _err(422, str(exc))
        except (runpod.RunPodError, httpx.HTTPError) as exc:
            _err(502, str(exc))
        return {"job": job.summary()}

    @app.post("/api/cloudrun/quantize")
    def cloudrun_quantize(body: dict = Body(...)):
        try:
            repo, _ = parse_repo(body.get("repo", ""))
            spec = cloudrun.quantize_spec(body.get("method", ""), repo, body.get("options") or {})
        except (cloudrun.CloudRunError, ValueError) as exc:
            _err(422, str(exc))
        return _cloud_launch(spec, body)

    @app.post("/api/cloudrun/distill")
    def cloudrun_distill(body: dict = Body(...)):
        try:
            spec = cloudrun.distill_spec(body.get("pipeline") or {})
        except cloudrun.CloudRunError as exc:
            _err(422, str(exc))
        return _cloud_launch(spec, body)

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

    # ------------------------------------------------------------ datasets (Data Studio)
    def _droot() -> Path:
        return dsets.root_dir(state.settings)

    def _dpath(name: str, must_exist: bool = True) -> Path:
        try:
            p = dsets.path_for(_droot(), name)
        except dsets.DatasetError as exc:
            _err(422, str(exc))
        if must_exist and not p.exists():
            _err(404, f"dataset {name} not found")
        return p

    def _job_done_meta(job, path: Path, **meta):
        job.meta["dataset"] = str(path.relative_to(_droot()))[:-len(".jsonl")]
        dsets.save_meta(path, **meta)

    @app.get("/api/datasets")
    def datasets_list():
        return {"root": str(_droot()), "datasets": dsets.list_datasets(_droot())}

    @app.get("/api/datasets/stats")
    def datasets_stats(name: str):
        return dsets.stats(_dpath(name))

    @app.get("/api/datasets/rows")
    def datasets_rows(name: str, offset: int = 0, limit: int = 50, q: str = ""):
        return dsets.preview(_dpath(name), max(0, offset), min(500, max(1, limit)), q)

    @app.post("/api/datasets/rows")
    def datasets_edit(body: dict = Body(...)):
        p = _dpath(body.get("name", ""))
        try:
            n = dsets.edit_rows(p, update={int(k): v for k, v in (body.get("update") or {}).items()},
                                delete=[int(i) for i in body.get("delete") or []], add=body.get("add") or [])
        except (dsets.DatasetError, ValueError) as exc:
            _err(422, str(exc))
        return {"rows": n}

    @app.post("/api/datasets/import")
    def datasets_import(body: dict = Body(...)):
        """kind: file (local path), content (text sent by the UI), hf (Hugging Face dataset viewer, as a job), empty."""
        kind = body.get("kind", "file")
        root = _droot()
        try:
            if kind == "hf":
                repo = (body.get("repo") or "").strip()
                if not cloudrun.is_repo_id(repo):
                    _err(422, "enter a Hugging Face dataset id (org/name)")
                name = dsets.unique_name(root, body.get("name") or repo.split("/")[-1])
                out = dsets.path_for(root, name)

                def run(job):
                    rows = dsets.import_hf(repo, body.get("config") or "", body.get("split") or "",
                                           int(body.get("max_rows") or 2000), state.settings.get("hf_token") or "",
                                           log=lambda m: state.jobs.log(job, m), cancelled=lambda: job.cancelled)
                    rows = dsets.rename_fields(rows, body.get("rename") or {})
                    dsets.write_rows(out, rows)
                    _job_done_meta(job, out, source=f"hf:{repo}", created=time.time())
                    state.jobs.log(job, f"✔ {len(rows)} rows saved as {name}")

                job = state.jobs.run_python("dataset", f"Import {repo}", run, meta={"dataset": name})
                return {"job": job.summary(), "name": name}
            if kind == "empty":
                name = dsets.unique_name(root, body.get("name") or "my-dataset")
                p = dsets.path_for(root, name)
                dsets.write_rows(p, body.get("rows") or [])
                dsets.save_meta(p, source="manual", created=time.time())
                return {"name": name}
            if kind == "content":
                fname = body.get("filename") or "pasted.jsonl"
                data = (body.get("content") or "").encode()
                src = f"upload:{fname}"
            else:
                fp = Path(body.get("path") or "").expanduser()
                if not fp.is_file():
                    _err(422, f"file not found: {fp}")
                fname, data, src = fp.name, fp.read_bytes(), str(fp)
            rows = dsets.rename_fields(dsets.parse_records(fname, data, body.get("text_mode") or "lines"), body.get("rename") or {})
            if not rows:
                _err(422, "no rows found in the file")
            name = dsets.unique_name(root, body.get("name") or Path(fname).stem)
            p = dsets.path_for(root, name)
            dsets.write_rows(p, rows)
            dsets.save_meta(p, source=src, created=time.time())
            return {"name": name, "rows": len(rows)}
        except dsets.DatasetError as exc:
            _err(422, str(exc))

    @app.post("/api/datasets/op")
    def datasets_op(body: dict = Body(...)):
        op, root = body.get("op"), _droot()
        try:
            if op == "delete":
                p = _dpath(body["name"])
                library.move_to_trash(str(p))
                if dsets.meta_path(p).exists():
                    dsets.meta_path(p).unlink()
                return {"ok": True}
            if op == "rename":
                p = _dpath(body["name"])
                new = dsets.path_for(root, body["to"])
                if new.exists():
                    _err(409, "a dataset with that name exists")
                p.rename(new)
                if dsets.meta_path(p).exists():
                    dsets.meta_path(p).rename(dsets.meta_path(new))
                return {"name": body["to"]}
            if op == "merge":
                srcs = [_dpath(n) for n in body.get("names") or []]
                if len(srcs) < 2:
                    _err(422, "pick at least two datasets")
                name = dsets.unique_name(root, body.get("to") or "merged")
                n = dsets.merge(srcs, dsets.path_for(root, name), bool(body.get("shuffle", True)))
                dsets.save_meta(dsets.path_for(root, name), source="merge:" + ",".join(body["names"]), created=time.time())
                return {"name": name, "rows": n}
            if op == "split":
                tr, va, a, b = dsets.split(_dpath(body["name"]), float(body.get("valid_fraction") or 0.1), int(body.get("seed") or 0))
                return {"train": tr.stem, "valid": va.stem, "train_rows": a, "valid_rows": b}
            if op == "sample":
                name = dsets.unique_name(root, body.get("to") or f"{body['name']}-sample")
                n = dsets.sample(_dpath(body["name"]), dsets.path_for(root, name), int(body.get("n") or 100), int(body.get("seed") or 0))
                return {"name": name, "rows": n}
            if op == "convert":
                target = body.get("target", "messages")
                if target not in ("messages", "prompt_completion", "text"):
                    _err(422, "target must be messages, prompt_completion or text")
                name = dsets.unique_name(root, body.get("to") or f"{body['name']}-{target}")
                n, skipped = dsets.convert(_dpath(body["name"]), dsets.path_for(root, name), target,
                                           body.get("fields") or None, body.get("system") or "")
                return {"name": name, "rows": n, "skipped": skipped}
        except (dsets.DatasetError, KeyError, ValueError, OSError) as exc:
            _err(422, str(exc))
        _err(422, f"unknown operation {op}")

    # ------------------------------------------------------------ knowledge curation
    def _curate_job(title: str, out_name: str, load, steps: dict, ai: dict | None, source: str):
        root = _droot()
        name = dsets.unique_name(root, out_name)
        out = dsets.path_for(root, name)

        def run(job):
            log = lambda m: state.jobs.log(job, m)  # noqa: E731
            rows = load(job, log)
            log(f"▶ curating {len(rows)} rows")
            rows, report = dsets.curate(rows, steps, log)
            if ai and ai.get("enabled") and rows and not job.cancelled:
                log(f"▶ AI quality scoring (keep score ≥ {ai.get('min_score', 3)})")
                rows, dropped = synth.ai_score(state, rows, provider=ai.get("provider"), min_score=int(ai.get("min_score", 3)),
                                               criteria=ai.get("criteria", ""), log=log, cancelled=lambda: job.cancelled)
                report["steps"].append({"step": "ai_score", "removed": len(dropped), "changed": 0, "left": len(rows), "reasons": {}})
                report["examples"] += [{"reason": why, "text": dsets.row_text(r)[:300]} for r, why in dropped[:10]]
                report["output"] = len(rows)
            dsets.write_rows(out, rows)
            _job_done_meta(job, out, source=source, created=time.time(), curation=report)
            job.meta["report"] = report
            log(f"✔ {len(rows)} rows saved as {name} (from {report['input']})")

        job = state.jobs.run_python("curate", title, run, meta={"dataset": name})
        return {"job": job.summary(), "name": name}

    @app.post("/api/datasets/curate")
    def datasets_curate(body: dict = Body(...)):
        src = _dpath(body.get("name", ""))
        return _curate_job(f"Curate {body['name']}", body.get("to") or f"{body['name']}-curated",
                           lambda job, log: dsets.read_rows(src), body.get("steps") or {}, body.get("ai"), f"curated:{body['name']}")

    @app.post("/api/knowledge/ingest")
    def knowledge_ingest(body: dict = Body(...)):
        sources = [s.strip() for s in body.get("sources") or [] if str(s).strip()]
        if not sources:
            _err(422, "add files, folders or web pages")
        chunk, overlap = int(body.get("chunk_chars") or 1500), int(body.get("overlap") or 150)

        def load(job, log):
            return dsets.ingest(sources, chunk_chars=chunk, overlap=overlap, log=log, cancelled=lambda: job.cancelled)

        steps = body.get("steps")
        if steps is None:
            steps = {k: {} for k in ("strip_html", "normalize", "length", "quality", "pii", "dedupe")}
        return _curate_job("Build knowledge dataset", body.get("name") or "knowledge", load, steps, body.get("ai"),
                           "knowledge:" + ", ".join(sources[:5]))

    @app.get("/api/datasets/curate/defaults")
    def curate_defaults():
        return {"steps": dsets.CURATE_DEFAULTS, "order": dsets.CURATE_ORDER}

    # ------------------------------------------------------------ synthetic data
    @app.get("/api/synth/options")
    def synth_options():
        return {"modes": synth.MODES, "defaults": synth.DEFAULTS,
                "templates": {k: {"title": v["title"], "packages": v["packages"], "code": v["code"]} for k, v in synth.CODE_TEMPLATES.items()},
                "providers": helper.providers(state)}

    @app.post("/api/synth/preview")
    def synth_preview(body: dict = Body(...)):
        cfg = {**(body.get("config") or {}), "count": int((body.get("config") or {}).get("per_call") or 5), "workers": 1}
        import tempfile
        tmp = Path(tempfile.mkdtemp()) / "preview.jsonl"
        try:
            stats = synth.generate(state, cfg, tmp)
        except (synth.SynthError, helper.HelperError) as exc:
            _err(400, str(exc))
        rows = dsets.read_rows(tmp) if tmp.exists() else []
        return {"rows": rows, "stats": stats}

    @app.post("/api/synth/run")
    def synth_run(body: dict = Body(...)):
        cfg = body.get("config") or {}
        try:
            helper.resolve(state, cfg.get("provider"))
        except helper.HelperError as exc:
            _err(400, str(exc))
        root = _droot()
        name = body.get("name") or f"synthetic-{cfg.get('mode', 'data')}"
        append = bool(body.get("append")) and dsets.path_for(root, name).exists()
        name = name if append else dsets.unique_name(root, name)
        out = dsets.path_for(root, name)

        def run(job):
            stats = synth.generate(state, cfg, out, job=job, log=lambda m: state.jobs.log(job, m))
            _job_done_meta(job, out, source=f"synthetic:{cfg.get('mode')}", created=time.time(),
                           synth={k: v for k, v in cfg.items() if k not in ("seed_examples",)}, stats=stats)

        job = state.jobs.run_python("synth", f"Generate {cfg.get('mode', 'data')} → {name}", run, meta={"dataset": name})
        return {"job": job.summary(), "name": name}

    @app.post("/api/synth/code/ai")
    def synth_code_ai(body: dict = Body(...)):
        if not (body.get("description") or "").strip():
            _err(422, "describe the data you want")
        try:
            return synth.write_code(state, body["description"], body.get("code") or "", body.get("provider"))
        except (synth.SynthError, helper.HelperError) as exc:
            _err(400, str(exc))

    def _llm_env(choice: str, remote: bool) -> dict:
        if not choice:
            return {}
        if choice == "gemini":
            key = state.settings.get("gemini_api_key")
            if not key:
                _err(400, "add a Gemini API key in Settings")
            return {"MODELER_LLM_URL": "https://generativelanguage.googleapis.com/v1beta/openai",
                    "MODELER_LLM_MODEL": state.settings.get("gemini_model") or "gemini-2.5-flash", "MODELER_LLM_KEY": key}
        try:
            ep = state.endpoints.route(choice.split(":", 1)[-1])
        except (KeyError, RuntimeError) as exc:
            _err(404, str(exc))
        if remote and re.search(r"//(localhost|127\.|0\.0\.0\.0)", ep.base_url):
            _err(422, f"{ep.name} runs on this machine - a RunPod pod cannot reach it; pick Gemini or a RunPod endpoint")
        return {"MODELER_LLM_URL": ep.base_url, "MODELER_LLM_MODEL": ep.model or "default", "MODELER_LLM_KEY": ep.api_key or ""}

    @app.post("/api/synth/code/run")
    def synth_code_run(body: dict = Body(...)):
        code = body.get("code") or ""
        try:
            pkgs = synth.packages(body.get("packages") or "")
            files = synth.code_files(code)
        except synth.SynthError as exc:
            _err(422, str(exc))
        n, seed = max(1, int(body.get("n") or 100)), int(body.get("seed") or 0)
        params = body.get("params") or {}
        if isinstance(params, str):
            try:
                params = json.loads(params or "{}")
            except ValueError:
                _err(422, "params must be JSON")
        root = _droot()
        base = re.sub(r"[^\w.-]+", "-", body.get("name") or "generated").strip("-.") or "generated"
        if body.get("where") == "runpod":
            name = dsets.unique_name(root, base)
            spec = synth.cloud_spec(code, pkgs, name, n, seed, params, _llm_env(body.get("llm") or "", True))
            return _cloud_launch(spec, {**body, "out_dir": str(root)})
        name = dsets.unique_name(root, base)
        out = dsets.path_for(root, name)
        work = Path(state.settings.get("download_dir")).expanduser() / "generators" / name
        work.mkdir(parents=True, exist_ok=True)
        for k, v in files.items():
            (work / k).write_text(v)
        env = {"MODELER_N": str(n), "MODELER_SEED": str(seed), "MODELER_PARAMS": json.dumps(params), "MODELER_OUT": str(out),
               **_llm_env(body.get("llm") or "", False)}
        job = state.jobs.start("generate", f"Generate data → {name}", synth.local_command(work, pkgs), cwd=str(work), env=env,
                               meta={"dataset": name})
        return {"job": job.summary(), "name": name}

    # ------------------------------------------------------------ training (fine-tune + neural-network head)
    @app.get("/api/train/options")
    def train_options():
        return {"objectives": training.OBJECTIVES, "methods": training.METHODS, "head_tasks": training.HEAD_TASKS,
                "layer_types": training.LAYER_TYPES, "activations": training.ACTIVATIONS,
                "finetune_defaults": training.FT_DEFAULTS, "head_defaults": training.HEAD_DEFAULTS,
                "runs_dir": str(Path(state.settings.get("download_dir")).expanduser() / "training-runs")}

    @app.post("/api/train/compile")
    def train_compile(body: dict = Body(...)):
        kind, cfg = body.get("kind", "finetune"), body.get("config") or {}
        name = re.sub(r"[^\w.-]+", "-", cfg.get("name") or (str(cfg.get("base") or "model").rstrip("/").split("/")[-1]
                                                            + ("-ft" if kind == "finetune" else "-head"))).strip("-.")
        out = body.get("out_dir") or str(Path(state.settings.get("download_dir")).expanduser() / "training-runs" / name)
        if kind == "finetune":
            res = training.compile_finetune(cfg, out, state.system().get("kind", "cpu"), _droot())
        elif kind == "head":
            res = training.compile_head(cfg, out, _droot())
        else:
            _err(422, "kind must be finetune or head")
        res.pop("uploads", None)
        if res["ok"] and (body.get("write") or body.get("run")):
            training.write_files(out, res["files"])
        if res["ok"] and body.get("run"):
            script = "run_train.sh" if kind == "finetune" else "run_head.sh"
            job = state.jobs.start("train", f"{'Fine-tune' if kind == 'finetune' else 'Train head'} → {name}",
                                   ["bash", str(Path(out).expanduser() / script)], cwd=str(Path(out).expanduser()),
                                   env={"HF_TOKEN": state.settings.get("hf_token") or None, "PYTHONUNBUFFERED": "1"},
                                   meta={"output": res["result"], "kind": kind})
            res["job"] = job.summary()
        return res

    @app.post("/api/cloudrun/train")
    def cloudrun_train(body: dict = Body(...)):
        try:
            spec = cloudrun.train_spec(body.get("kind", "finetune"), body.get("config") or {}, _droot())
        except cloudrun.CloudRunError as exc:
            _err(422, str(exc))
        return _cloud_launch(spec, body)

    return app
