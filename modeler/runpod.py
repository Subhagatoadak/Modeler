"""Minimal RunPod client: live GPU prices, and one-click vLLM pods."""

from __future__ import annotations

import os

import httpx

GRAPHQL = os.environ.get("RUNPOD_GRAPHQL_URL", "https://api.runpod.io/graphql")
REST = os.environ.get("RUNPOD_REST_URL", "https://rest.runpod.io/v1")


class RunPodError(RuntimeError):
    pass


def _headers(api_key: str) -> dict:
    if not api_key:
        raise RunPodError("Add your RunPod API key in Settings (runpod.io → Settings → API Keys).")
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def _check(r: httpx.Response) -> dict | list:
    if r.status_code >= 400:
        raise RunPodError(f"RunPod API error {r.status_code}: {r.text[:400]}")
    return r.json() if r.content else {}


def gpu_prices(api_key: str) -> list[dict]:
    q = "query { gpuTypes { id displayName memoryInGb securePrice communityPrice } }"
    r = httpx.post(GRAPHQL, json={"query": q}, headers=_headers(api_key), timeout=30)
    data = _check(r)
    if data.get("errors"):
        raise RunPodError(str(data["errors"])[:400])
    return data.get("data", {}).get("gpuTypes", [])


def create_pod(api_key: str, *, name: str, image: str, gpu_type_id: str, gpu_count: int = 1, env: dict | None = None,
               entrypoint: list[str] | None = None, start_cmd: list[str] | None = None, cloud_type: str = "SECURE",
               volume_gb: int = 100, container_disk_gb: int = 40, ports: list[str] | None = None) -> dict:
    """Create a GPU pod (RunPod REST v1). Returns the pod object (with "id")."""
    body = {
        "name": name, "imageName": image, "gpuTypeIds": [gpu_type_id], "gpuCount": gpu_count, "cloudType": cloud_type,
        "containerDiskInGb": container_disk_gb, "volumeInGb": volume_gb, "volumeMountPath": "/workspace",
        "ports": ports or ["8000/http"], "env": env or {},
    }
    if entrypoint is not None:
        body["dockerEntrypoint"] = entrypoint
    if start_cmd is not None:
        body["dockerStartCmd"] = start_cmd
    r = httpx.post(f"{REST}/pods", json=body, headers=_headers(api_key), timeout=60)
    return _check(r)


def create_vllm_pod(
    api_key: str,
    *,
    name: str,
    model: str,
    gpu_type_id: str,
    gpu_count: int = 1,
    max_model_len: int = 8192,
    vllm_api_key: str,
    hf_token: str = "",
    cloud_type: str = "SECURE",
    volume_gb: int = 100,
    container_disk_gb: int = 40,
    quantization: str | None = None,
    image: str = "vllm/vllm-openai:latest",
) -> dict:
    args = [
        "--model", model, "--host", "0.0.0.0", "--port", "8000",
        "--max-model-len", str(max_model_len), "--api-key", vllm_api_key,
        "--gpu-memory-utilization", "0.92",
    ]
    if gpu_count > 1:
        args += ["--tensor-parallel-size", str(gpu_count)]
    if quantization:
        args += ["--quantization", quantization]
    env = {"HF_HOME": "/workspace/hf"}
    if hf_token:
        env["HF_TOKEN"] = hf_token
    return create_pod(api_key, name=name, image=image, gpu_type_id=gpu_type_id, gpu_count=gpu_count, env=env,
                      start_cmd=args, cloud_type=cloud_type, volume_gb=volume_gb, container_disk_gb=container_disk_gb)


def list_pods(api_key: str) -> list[dict]:
    return _check(httpx.get(f"{REST}/pods", headers=_headers(api_key), timeout=30))


def get_pod(api_key: str, pod_id: str) -> dict:
    return _check(httpx.get(f"{REST}/pods/{pod_id}", headers=_headers(api_key), timeout=30))


def terminate_pod(api_key: str, pod_id: str) -> None:
    _check(httpx.delete(f"{REST}/pods/{pod_id}", headers=_headers(api_key), timeout=30))


def proxy_url(pod_id: str, port: int = 8000) -> str:
    return f"https://{pod_id}-{port}.proxy.runpod.net/v1"


def proxy_root(pod_id: str, port: int = 8000) -> str:
    return os.environ.get("RUNPOD_PROXY_TEMPLATE", "https://{pod}-{port}.proxy.runpod.net").format(pod=pod_id, port=port)
