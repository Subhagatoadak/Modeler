"""Self-updater: watches an "updates" folder for a newer Modeler build and installs it.

Release files are recognised by name:  Modeler-<version>[-arch].dmg      (macOS)
                                      Modeler-<version>[-arch].AppImage (Linux)
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import __version__
from .config import app_dir

NAME_RE = re.compile(r"^Modeler[-_ ]v?(\d+(?:\.\d+){0,3})(?:[-_.][\w.-]*)?\.(dmg|AppImage)$", re.I)


def parse_version(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", text)[:4]) or (0,)


def build_info() -> dict:
    """Written by the packaging scripts (records the default updates folder)."""
    p = Path(__file__).parent / "_build_info.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def default_update_dir() -> str:
    # ~/Modeler-updates: macOS privacy protection does not cover it (unlike ~/Documents, ~/Desktop, ~/Downloads)
    return build_info().get("update_dir") or str(Path.home() / "Modeler-updates")


def platform_ext() -> str:
    return "dmg" if sys.platform == "darwin" else "appimage"


def running_bundle() -> Path | None:
    """Path of the installed .app (macOS) or AppImage (Linux) we run from, if packaged."""
    if os.environ.get("APPIMAGE"):
        return Path(os.environ["APPIMAGE"])
    if getattr(sys, "frozen", False) and sys.platform == "darwin":
        for parent in Path(sys.executable).resolve().parents:
            if parent.suffix == ".app":
                return parent
    return None


def check(update_dir: str | None, ext: str | None = None, current: str = __version__) -> dict:
    folder = Path(update_dir or default_update_dir()).expanduser()
    result = {"current": current, "folder": str(folder), "available": False, "latest": None,
              "file": None, "packaged": running_bundle() is not None}
    if not folder.is_dir():
        result["error"] = "updates folder not found"
        return result
    ext = (ext or platform_ext()).lower()
    arch = os.uname().machine
    best = None
    try:
        entries = list(folder.iterdir())
    except PermissionError:
        result["error"] = ("macOS blocked access to this folder (Documents, Desktop and Downloads need permission in "
                           "System Settings → Privacy & Security → Files and Folders). Use a folder outside them, "
                           "e.g. ~/Modeler-updates")
        result["blocked"] = True
        return result
    for f in entries:
        m = NAME_RE.match(f.name)
        if not m or m.group(2).lower() != ext or not f.is_file():
            continue
        if ext == "appimage" and (("x86_64" in f.name and arch != "x86_64") or ("aarch64" in f.name and arch != "aarch64")):
            continue
        v = parse_version(m.group(1))
        if best is None or v > best[0] or (v == best[0] and f.stat().st_mtime > best[1].stat().st_mtime):
            best = (v, f)
    if best:
        result.update(latest=".".join(map(str, best[0])), file=str(best[1]), size=best[1].stat().st_size,
                      available=best[0] > parse_version(current))
    return result


def _stage_from_dmg(dmg: Path) -> Path:
    stage = app_dir() / "update-staging"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    mount = Path(tempfile.mkdtemp(prefix="modeler-dmg-"))
    subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-noautoopen", "-mountpoint", str(mount), str(dmg)],
                   check=True, capture_output=True, timeout=180)
    try:
        apps = list(mount.glob("*.app"))
        if not apps:
            raise RuntimeError("no .app inside the DMG")
        subprocess.run(["ditto", str(apps[0]), str(stage / apps[0].name)], check=True, capture_output=True, timeout=600)
        return stage / apps[0].name
    finally:
        subprocess.run(["hdiutil", "detach", str(mount), "-quiet"], capture_output=True, timeout=60)


def install(file: str) -> dict:
    """Stage the update, then spawn a helper that swaps it in after this process exits and relaunches."""
    src = Path(file)
    if not src.is_file():
        raise FileNotFoundError(file)
    pid = os.getpid()
    q = shlex.quote
    current = running_bundle()
    if sys.platform == "darwin":
        new_app = _stage_from_dmg(src)
        target = current or Path("/Applications/Modeler.app")
        script = f"""
while kill -0 {pid} 2>/dev/null; do sleep 0.5; done
rm -rf {q(str(target))}
ditto {q(str(new_app))} {q(str(target))}
xattr -dr com.apple.quarantine {q(str(target))} 2>/dev/null || true
rm -rf {q(str(new_app.parent))}
[ -z "${{MODELER_NO_RELAUNCH:-}}" ] && open {q(str(target))}
"""
    else:
        target = current or (Path.home() / "Applications" / "Modeler.AppImage")
        target.parent.mkdir(parents=True, exist_ok=True)
        script = f"""
while kill -0 {pid} 2>/dev/null; do sleep 0.5; done
cp -f {q(str(src))} {q(str(target))}.new && mv -f {q(str(target))}.new {q(str(target))}
chmod +x {q(str(target))}
[ -z "${{MODELER_NO_RELAUNCH:-}}" ] && nohup {q(str(target))} >/dev/null 2>&1 &
"""
    with open(app_dir() / "update.log", "a") as fh:
        subprocess.Popen(["/bin/bash", "-c", script], stdout=fh, stderr=fh, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    return {"ok": True, "target": str(target), "restart": True}


# ---------------------------------------------------------------------------- GitHub releases
GITHUB_API = os.environ.get("MODELER_GITHUB_API", "https://api.github.com")


def pick_asset(assets: list[dict], ext: str | None = None, arch: str | None = None) -> dict | None:
    """The release asset for this platform: Modeler-<v>-<arch>.dmg on macOS, .AppImage on Linux."""
    ext = (ext or platform_ext()).lower()
    arch = arch or os.uname().machine
    aliases = {"arm64": {"arm64", "aarch64"}, "aarch64": {"arm64", "aarch64"}, "x86_64": {"x86_64", "amd64", "x64"}}
    mine = aliases.get(arch, {arch})
    other = set().union(*aliases.values()) - mine
    best = None
    for a in assets:
        m = NAME_RE.match(a.get("name", ""))
        if not m or m.group(2).lower() != ext:
            continue
        low = a["name"].lower()
        if any(o in low for o in other) and not any(x in low for x in mine):
            continue  # built for another CPU
        score = 1 if any(x in low for x in mine) else 0
        if best is None or score > best[0]:
            best = (score, a)
    return best[1] if best else None


def check_github(repo: str, current: str = __version__, ext: str | None = None, arch: str | None = None,
                 timeout: float = 15) -> dict:
    """Latest GitHub release of `repo` ("owner/name") with an asset for this platform."""
    import httpx

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo or ""):
        return {"error": "set the GitHub repository as owner/name"}
    try:
        r = httpx.get(f"{GITHUB_API}/repos/{repo}/releases/latest", timeout=timeout,
                      headers={"Accept": "application/vnd.github+json", "User-Agent": "Modeler-updater"})
    except httpx.HTTPError as exc:
        return {"error": f"GitHub unreachable: {exc}"}
    if r.status_code == 404:
        return {"error": f"no published release in {repo} (or the repository is private)"}
    if r.status_code != 200:
        return {"error": f"GitHub API error {r.status_code}"}
    rel = r.json()
    asset = pick_asset(rel.get("assets") or [], ext, arch)
    version = ".".join(map(str, parse_version(rel.get("tag_name") or "")))
    out = {"repo": repo, "latest": version, "tag": rel.get("tag_name"), "notes": (rel.get("body") or "")[:4000],
           "html_url": rel.get("html_url"), "available": False}
    if not asset:
        out["error"] = f"release {rel.get('tag_name')} has no {(ext or platform_ext())} for this computer"
        return out
    v = parse_version(NAME_RE.match(asset["name"]).group(1))
    out.update(file_name=asset["name"], url=asset["browser_download_url"], size=asset.get("size"),
               latest=".".join(map(str, v)), available=v > parse_version(current))
    return out
