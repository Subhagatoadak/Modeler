"""Thin Hugging Face Hub client (no huggingface_hub dependency)."""

from __future__ import annotations

import re
from urllib.parse import quote, urlparse

import httpx

REPO_RE = re.compile(r"^[\w.\-]+(/[\w.\-]+)?$")
TYPE_PREFIX = {"model": "", "dataset": "datasets/", "space": "spaces/"}


def parse_repo(text: str) -> tuple[str, str]:
    """Accept 'org/name' or a huggingface.co URL. Returns (repo_id, repo_type)."""
    text = text.strip().strip("/")
    repo_type = "model"
    if text.startswith(("http://", "https://")):
        parts = [p for p in urlparse(text).path.split("/") if p]
        if parts and parts[0] in ("datasets", "spaces"):
            repo_type = parts[0][:-1]
            parts = parts[1:]
        text = "/".join(parts[:2])
    elif text.startswith(("datasets/", "spaces/")):
        kind, text = text.split("/", 1)
        repo_type = kind[:-1]
    if not REPO_RE.match(text):
        raise ValueError(f"not a valid Hugging Face repo id: {text!r}")
    return text, repo_type


class HFClient:
    def __init__(self, endpoint: str = "https://huggingface.co", token: str | None = None, timeout: float = 20.0):
        self.endpoint = endpoint.rstrip("/")
        self.token = token or None
        self.timeout = timeout

    def _client(self) -> httpx.Client:
        headers = {"User-Agent": "Modeler/0.1"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return httpx.Client(headers=headers, timeout=self.timeout, follow_redirects=True)

    def search(self, query: str = "", limit: int = 24, filter_tag: str | None = None, sort: str = "downloads") -> list[dict]:
        params = {"search": query, "limit": str(limit), "sort": sort, "direction": "-1"}
        if filter_tag:
            params["filter"] = filter_tag
        with self._client() as c:
            r = c.get(f"{self.endpoint}/api/models", params=params)
            r.raise_for_status()
            items = r.json()
        return [
            {
                "id": m.get("id") or m.get("modelId"),
                "downloads": m.get("downloads", 0),
                "likes": m.get("likes", 0),
                "pipeline_tag": m.get("pipeline_tag"),
                "library": m.get("library_name"),
                "tags": (m.get("tags") or [])[:12],
                "updated": m.get("lastModified") or m.get("createdAt"),
                "gated": m.get("gated", False),
            }
            for m in items
        ]

    def model_info(self, repo: str, repo_type: str = "model") -> dict:
        with self._client() as c:
            r = c.get(f"{self.endpoint}/api/{repo_type}s/{repo}")
            r.raise_for_status()
            m = r.json()
        card = m.get("cardData") or {}
        st = m.get("safetensors") or {}
        gguf = m.get("gguf") or {}
        return {
            "id": m.get("id", repo),
            "repo_type": repo_type,
            "gated": m.get("gated", False),
            "private": m.get("private", False),
            "downloads": m.get("downloads", 0),
            "likes": m.get("likes", 0),
            "pipeline_tag": m.get("pipeline_tag"),
            "library": m.get("library_name"),
            "license": card.get("license") if isinstance(card, dict) else None,
            "tags": (m.get("tags") or [])[:20],
            "params": st.get("total") or gguf.get("total"),
            "params_by_dtype": st.get("parameters"),
            "gguf": gguf or None,
            "updated": m.get("lastModified"),
            "sha": m.get("sha"),
        }

    def list_files(self, repo: str, revision: str = "main", repo_type: str = "model") -> list[dict]:
        url = f"{self.endpoint}/api/{repo_type}s/{repo}/tree/{quote(revision, safe='')}?recursive=true"
        out: list[dict] = []
        with self._client() as c:
            while url:
                r = c.get(url)
                r.raise_for_status()
                for e in r.json():
                    if e.get("type") != "file":
                        continue
                    lfs = e.get("lfs") or {}
                    out.append({"path": e["path"], "size": e.get("size") or lfs.get("size"), "sha256": lfs.get("oid")})
                url = r.links.get("next", {}).get("url")
        return out

    def resolve_url(self, repo: str, path: str, revision: str = "main", repo_type: str = "model") -> str:
        return (
            f"{self.endpoint}/{TYPE_PREFIX[repo_type]}{repo}/resolve/"
            f"{quote(revision, safe='')}/{quote(path)}"
        )

    def get_text(self, repo: str, path: str, revision: str = "main", repo_type: str = "model", limit: int = 200_000) -> str | None:
        with self._client() as c:
            r = c.get(self.resolve_url(repo, path, revision, repo_type))
            if r.status_code != 200:
                return None
            return r.text[:limit]

    def find_quantized(self, repo: str, methods: tuple[str, ...] = ("awq", "gptq"), limit: int = 8) -> list[dict]:
        """Pre-quantized INT4 versions of `repo` that vLLM can serve (AWQ / GPTQ), best match first.

        Ranking: same organisation first, then repos named exactly "<name>-AWQ"/"-GPTQ-Int4", then downloads.
        """
        base = repo.split("/")[-1]
        org = repo.split("/")[0] if "/" in repo else ""
        seen: dict[str, dict] = {}
        for method in methods:
            try:
                found = self.search(f"{base}-{method}", limit=30)
                found += self.search(base, limit=40, filter_tag=method)
            except httpx.HTTPError:
                continue
            for m in found:
                rid = m.get("id") or ""
                low = rid.lower()
                if base.lower() not in low or method not in low or rid in seen:
                    continue
                if any(x in low for x in ("gguf", "mlx", "exl2", "onnx", "int8", "8bit", "w8a")):
                    continue
                name = rid.split("/")[-1].lower()
                exact = name in (f"{base}-{method}".lower(), f"{base}-{method}-int4".lower(), f"{base}-int4-{method}".lower())
                seen[rid] = {"id": rid, "method": method, "downloads": m.get("downloads", 0),
                             "same_org": bool(org) and rid.split("/")[0].lower() == org.lower(), "exact": exact}
        ranked = sorted(seen.values(), key=lambda m: (not m["same_org"], not m["exact"], -m["downloads"]))
        return ranked[:limit]
