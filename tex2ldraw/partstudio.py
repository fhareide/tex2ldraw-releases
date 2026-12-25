"""LDraw Part Studio, the editor for LDraw parts by the same author: finding it, downloading it
when it is missing, and opening parts in it.

A running Part Studio listens on 127.0.0.1 and writes its port and a token to instance.json in
its settings folder; a part handed to it there opens as a new tab in the open window, which
comes to the front. With none running, the program is started with the part. It is looked for
where installs go on each system and in tex2ldraw's own settings folder, where tex2ldraw puts
the latest release when the user asks it to (checked against GitHub's size and SHA-256, as
tex2ldraw's own updates are). LDRAW_PART_STUDIO names the program to use instead.

Part Studio finds tex2ldraw the same way and asks a running one to show prints through
/api/inbox (server.App.api_inbox).
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile

from . import config, updates

REPO = "fhareide/ldraw-part-studio"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
PAGE = f"https://github.com/{REPO}/releases/latest"
DOWNLOADS = f"https://github.com/{REPO}/releases/download/"


def settings_dir(plat: str = sys.platform) -> str:
    """Part Studio's settings folder (its settings.rs config_dir)."""
    home = os.path.expanduser("~")
    if plat == "win32":
        return os.path.join(os.environ.get("APPDATA") or tempfile.gettempdir(), "LDraw Part Studio")
    if plat == "darwin":
        return os.path.join(home, "Library", "Application Support", "LDraw Part Studio")
    return os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config"), "ldraw-part-studio")


def download_dir() -> str:
    """Where tex2ldraw keeps the Part Studio it downloaded."""
    return os.path.join(os.path.dirname(config.config_path()), "partstudio")


def _program_in(folder: str, plat: str = sys.platform) -> str | None:
    """The program in an unpacked release folder (or the .app on macOS)."""
    if plat == "darwin":
        p = os.path.join(folder, "Contents", "MacOS", "ldraw-part-studio")
    else:
        p = os.path.join(folder, "ldraw-part-studio.exe" if plat == "win32" else "ldraw-part-studio")
    return p if os.path.isfile(p) else None


def find(plat: str = sys.platform) -> str | None:
    """The Part Studio program to start, or None."""
    if os.environ.get("LDRAW_PART_STUDIO"):
        return os.environ["LDRAW_PART_STUDIO"]
    home = os.path.expanduser("~")
    places = []
    if plat == "darwin":
        places += [os.path.join(d, "LDraw Part Studio.app") for d in
                   ("/Applications", os.path.join(home, "Applications"), os.path.join(home, "Downloads"))]
    elif plat == "win32":
        for var in ("LOCALAPPDATA", "ProgramFiles"):
            if os.environ.get(var):
                places.append(os.path.join(os.environ[var], *(["Programs"] if var == "LOCALAPPDATA" else []),
                                           "LDraw Part Studio"))
    else:
        places += ["/opt/ldraw-part-studio", os.path.join(home, ".local", "share", "ldraw-part-studio")]
    for folder in places:
        if p := _program_in(folder, plat):
            return p
    on_path = shutil.which("ldraw-part-studio")
    if on_path:
        return on_path
    # a release unpacked where it was saved: the newest in Downloads or on the Desktop
    found = []
    for d in (os.path.join(home, "Downloads"), os.path.join(home, "Desktop")):
        for folder in glob.glob(os.path.join(d, "ldraw-part-studio-*")):
            if os.path.isdir(folder):
                # a zip unpacked into a folder of its own name holds the release folder once more
                p = _program_in(folder, plat) or next(
                    (q for sub in glob.glob(os.path.join(folder, "ldraw-part-studio-*")) if (q := _program_in(sub, plat))), None)
                if p:
                    found.append((updates.parse(os.path.basename(folder)[len("ldraw-part-studio-"):].split("-")[0]), p))
    if found:
        return max(found)[1]
    own = download_dir()
    return _program_in(os.path.join(own, "LDraw Part Studio.app") if plat == "darwin" else os.path.join(own, "app"), plat)


def hand_over(paths: list[str], timeout: float = 5.0) -> bool:
    """Give the parts to a running Part Studio. True when it took them."""
    try:
        with open(os.path.join(settings_dir(), "instance.json"), encoding="utf-8") as f:
            info = json.load(f)
        port, token = int(info["port"]), str(info["token"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
            s.sendall(f"{token}\n{json.dumps({'open': [os.path.abspath(p) for p in paths]})}\n".encode("utf-8"))
            answer = s.makefile("r", encoding="utf-8").readline()
    except OSError:
        return False
    return answer.strip() == "ok"


def open_parts(paths: list[str], popen=subprocess.Popen, wait: float = 20.0) -> str:
    """Open the parts in Part Studio: "sent" to the running window, "started" a new one, or
    "missing" when there is no Part Studio to start.

    A mesh (.obj) is only made into a part by a window that is running: it is handed over once
    the new one answers, for up to `wait` seconds. Part Studio before 0.3.0 never does."""
    if hand_over(paths):
        return "sent"
    program = find()
    if not program:
        return "missing"
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {"start_new_session": True}
    mesh = any(p.lower().endswith(".obj") for p in paths)
    popen([program, *([] if mesh else [os.path.abspath(p) for p in paths])], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL, **kw)
    if mesh:
        end = time.monotonic() + wait
        while not hand_over(paths):
            if time.monotonic() > end:
                raise ValueError("LDraw Part Studio was started but did not take the part. That needs version 0.3.0 "
                                 f"or later: get the newest from {PAGE}, then try again.")
            time.sleep(0.3)
    return "started"


def latest(timeout: float = 10.0) -> dict:
    """The latest release's file for this system: {version, name, size, download, sha256}."""
    import urllib.request
    from . import net
    req = urllib.request.Request(API, headers={"User-Agent": "tex2ldraw", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout, context=net.SSL) as r:
        rel = json.load(r)
    return pick(rel)


def pick(rel: dict, plat: str = sys.platform) -> dict:
    version = str(rel.get("tag_name") or "").lstrip("vV")
    asset = updates.platform_asset(rel.get("assets") or [], plat)
    if not asset:
        raise ValueError(f"LDraw Part Studio {version} has no download for this system.")
    url, sha = str(asset.get("browser_download_url") or ""), updates._sha256_of(asset)
    if not url.startswith(DOWNLOADS):
        raise ValueError("The download is not where LDraw Part Studio's releases are.")
    if not sha:
        raise ValueError("GitHub gives no checksum for the download, so it cannot be checked.")
    return {"version": version, "name": asset.get("name"), "size": int(asset.get("size") or 0), "download": url,
            "sha256": sha}


def install(report=None, cancelled=None, run=subprocess.run, info: dict | None = None) -> str:
    """Download the latest Part Studio into download_dir and unpack it. Its program."""
    info = info or latest()
    say = report or (lambda done, total, label: None)
    own = download_dir()
    os.makedirs(own, exist_ok=True)
    work = tempfile.mkdtemp(prefix="tex2ldraw-partstudio-")
    try:
        got = os.path.join(work, info["name"])
        updates.download(info["download"], got, info["size"], info["sha256"],
                         lambda d, t: say(d, t, f"Downloading LDraw Part Studio {info['version']}"), cancelled)
        say(0, 0, "Unpacking…")
        if sys.platform == "darwin":
            dest = os.path.join(own, "LDraw Part Studio.app")
            updates._remove(dest)
            updates._unpack_macos(got, dest, run)
            program = _program_in(dest)
        else:
            unpacked = os.path.join(work, "unpacked")
            if got.endswith(".zip"):
                with zipfile.ZipFile(got) as z:
                    z.extractall(unpacked)
            else:
                import tarfile
                with tarfile.open(got, "r:gz") as t:
                    try:
                        t.extractall(unpacked, filter="data")
                    except TypeError:  # Python before the extraction filters: the archive is checked above
                        t.extractall(unpacked)
            # the release folder inside (ldraw-part-studio-<version>-<system>), as app/
            inner = next((os.path.join(unpacked, n) for n in os.listdir(unpacked)
                          if os.path.isdir(os.path.join(unpacked, n))), unpacked)
            dest = os.path.join(own, "app")
            updates._remove(dest)
            shutil.move(inner, dest)
            program = _program_in(dest)
            if program and sys.platform != "win32":
                os.chmod(program, 0o755)
        if not program:
            raise ValueError("The download holds no LDraw Part Studio program.")
        with open(os.path.join(own, "version.txt"), "w", encoding="utf-8") as f:
            f.write(info["version"])
        return program
    finally:
        shutil.rmtree(work, ignore_errors=True)


# -- tex2ldraw's own address, for Part Studio ---------------------------------------------------
def instance_file() -> str:
    return os.path.join(os.path.dirname(config.config_path()), "instance.json")


def announce(port: int) -> str:
    """Write the port this tex2ldraw's page is served on, for Part Studio. The text written."""
    text = json.dumps({"port": port, "pid": os.getpid()})
    path = instance_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def withdraw(text: str) -> None:
    """Remove the address file, if it is still this tex2ldraw's own."""
    try:
        with open(instance_file(), encoding="utf-8") as f:
            mine = f.read() == text
        if mine:  # closed first: Windows does not remove a file that is open
            os.remove(instance_file())
    except OSError:
        pass
