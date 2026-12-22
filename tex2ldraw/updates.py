"""Is there a newer tex2ldraw? Asks GitHub for its latest release.

Only the release's version, notes and download links are read; nothing is sent but the
request itself (with a plain "tex2ldraw" User-Agent).

A packaged app can also put the new version in its own place (install, then relaunch): the
release's file for this system is downloaded next to the app, checked against the size and
SHA-256 GitHub reports for it, and swapped in under the name the app already has. The one-file
Windows .exe and Linux binary are renamed aside (a running program can be renamed, not
overwritten) and the macOS .app bundle is taken out of the .dmg; what was moved aside is
deleted at the next start (cleanup). On macOS the new bundle is unpacked, and the old one moved
aside, under the app's own name in a hidden folder next to it (STAGE): macOS remembers a bundle
by the name it first saw, so one unpacked as tex2ldraw.app.new went on being called that. Where that cannot work (run from source, a folder that
cannot be written to, a macOS app not moved to Applications) can_update says why, and the
download link is what is left.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from . import __version__

REPO = "fhareide/tex2ldraw-releases"  # GitHub forwards this once the repo is renamed
API = f"https://api.github.com/repos/{REPO}/releases/latest"
PAGE = f"https://github.com/{REPO}/releases/latest"
# the only places a new version is taken from: the repo under its name now, and under the one it is to get
OURS = re.compile(r"https://github\.com/fhareide/tex2ldraw(-releases)?/")
DOWNLOADS = re.compile(OURS.pattern + r"releases/download/")
TTL = 3600.0  # seconds an answer is kept before GitHub is asked again
OLD, NEW = ".old", ".new"  # next to the app: the version moved aside, and the new one before the swap
STAGE = ".tex2ldraw-update"  # macOS: the hidden folder next to the app for the new bundle and the old ones

_lock = threading.Lock()
_last: tuple[float, dict] | None = None


def parse(v: str) -> tuple[int, ...]:
    """0.23.8 -> (0, 23, 8); v0.23.8 too; whatever is not a number counts as 0."""
    return tuple(int(x) if x.isdigit() else 0 for x in re.findall(r"[^.]+", (v or "").strip().lstrip("vV")))


def newer(latest: str, current: str | None = None) -> bool:
    a, b = parse(latest), parse(current or __version__)
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


def platform_asset(assets: list[dict], plat: str = sys.platform) -> dict | None:
    """The release file for this system: the Windows .exe, the macOS .dmg or the Linux .tar.gz."""
    want = {"win32": "windows", "darwin": "macos"}.get(plat, "linux")
    for a in assets:
        if want in (a.get("name") or "").lower():
            return a
    return None


def _fetch(timeout: float) -> dict:
    import urllib.request
    from . import net
    req = urllib.request.Request(API, headers={"User-Agent": "tex2ldraw", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout, context=net.SSL) as r:
        return json.load(r)


def check(force: bool = False, timeout: float = 10.0, fetch=None) -> dict:
    """{current, latest, newer, page, download, name, size, sha256, notes, published} or
    {current, error}. sha256 is the hex digest GitHub gives for the file ("" when it gives none)."""
    global _last
    with _lock:
        if not force and _last and time.time() - _last[0] < TTL:
            return dict(_last[1])
    try:
        rel = (fetch or _fetch)(timeout)
        latest = str(rel.get("tag_name") or rel.get("name") or "").lstrip("vV")
        if not latest:
            raise ValueError("no version in the latest release")
        asset = platform_asset(rel.get("assets") or [])
        out = {"current": __version__, "latest": latest, "newer": newer(latest),
               "page": rel.get("html_url") or PAGE, "notes": rel.get("body") or "",
               "published": rel.get("published_at") or "",
               "download": asset.get("browser_download_url") if asset else None,
               "name": asset.get("name") if asset else None, "size": asset.get("size") if asset else None,
               "sha256": _sha256_of(asset)}
    except Exception as e:  # noqa: BLE001 - offline, rate-limited, …: said, not raised
        return {"current": __version__, "error": f"Could not reach GitHub ({type(e).__name__}: {e})"}
    with _lock:
        _last = (time.time(), out)
    return dict(out)


# -- the app replacing itself ----------------------------------------------------------------
class Refused(Exception):
    """The app cannot update itself here; the message is for the user, who has the download link."""


def _sha256_of(asset: dict | None) -> str:
    """The hex SHA-256 in a release asset's "digest" ("sha256:<hex>"), or ""."""
    m = re.fullmatch(r"sha256:([0-9a-f]{64})", str((asset or {}).get("digest") or "").strip().lower())
    return m.group(1) if m else ""


def _writable(folder: str) -> bool:
    """A file can be made in the folder (tried: os.access says little on Windows)."""
    try:
        fd, path = tempfile.mkstemp(prefix=".tex2ldraw-", dir=folder)
        os.close(fd)
        os.remove(path)
        return True
    except OSError:
        return False


def target(plat: str | None = None, exe: str | None = None, frozen: bool | None = None) -> str:
    """What an update replaces: the running one-file program, or on macOS the .app bundle it runs
    from. Refused (with the sentence for the user; "" when simply not packaged) where it cannot be."""
    plat = plat or sys.platform
    if not (getattr(sys, "frozen", False) if frozen is None else frozen):
        raise Refused("")
    path = os.path.realpath(exe or sys.executable)
    if plat == "darwin":
        app = path
        while app and not app.lower().endswith(".app"):
            up = os.path.dirname(app)
            app = "" if up == app else up
        if not app:
            raise Refused("This tex2ldraw is not an app bundle, so it cannot update itself.")
        parts = app.replace("\\", "/")
        move = "Move tex2ldraw to the Applications folder and start it from there; then it can update itself."
        if "/AppTranslocation/" in parts:  # Gatekeeper runs a just-downloaded app from a read-only copy
            raise Refused("macOS is running tex2ldraw from a temporary copy. " + move)
        if parts.startswith("/Volumes/") or not _writable(os.path.dirname(app)):
            raise Refused("tex2ldraw is running from a place it cannot change (the disk image, or a folder "
                          "you cannot write to). " + move)
        return app
    if not _writable(os.path.dirname(path)):
        raise Refused(f"tex2ldraw cannot write to its own folder ({os.path.dirname(path)}), so it cannot "
                      "update itself there. Move it to a folder of your own, or download the new version.")
    return path


def can_update(**where) -> tuple[bool, str]:
    """(the app can replace itself, the sentence saying why not: "" when it is just not packaged)."""
    try:
        target(**where)
        return True, ""
    except Refused as e:
        return False, str(e)


def _open(url: str, timeout: float):
    import urllib.request
    from . import net
    req = urllib.request.Request(url, headers={"User-Agent": "tex2ldraw", "Accept": "application/octet-stream"})
    return urllib.request.urlopen(req, timeout=timeout, context=net.SSL)


def download(url: str, dest: str, size: int, sha256: str, report=None, cancelled=None, opener=None,
             timeout: float = 60.0) -> str:
    """Download url to dest and check it: exactly size bytes with this SHA-256, else it is deleted
    and ValueError says which was wrong. report(bytes so far, size); cancelled() true stops it
    (progress.Cancelled)."""
    from . import progress
    h, got = hashlib.sha256(), 0
    try:
        with (opener or _open)(url, timeout) as r, open(dest, "wb") as f:
            while chunk := r.read(1 << 18):
                if cancelled and cancelled():
                    raise progress.Cancelled("cancelled")
                got += len(chunk)
                if got > size:
                    break
                f.write(chunk)
                h.update(chunk)
                if report:
                    report(got, size)
        if got != size:
            raise ValueError(f"The download is not the size GitHub gives for it ({got} bytes, not {size}).")
        if h.hexdigest() != sha256.lower():
            raise ValueError("The download does not match the checksum GitHub gives for it.")
    except BaseException:
        _remove(dest)
        raise
    return dest


def _remove(path: str) -> bool:
    """Delete a file or folder if it is there; False when it could not be (still in use)."""
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.remove(path)
        return True
    except OSError:
        return False


def _aside(path: str, plat: str) -> str:
    """A free name for the version moved aside: <path>.old, or .old1, .old2 … while an earlier one
    cannot be deleted yet; on macOS <STAGE>/old, old1 … /<the app's own name>."""
    folder, base = os.path.split(path)
    for n in range(50):
        if plat == "darwin":
            box = os.path.join(folder, STAGE, "old" + (str(n) if n else ""))
            if _remove(box):
                os.makedirs(box)
                return os.path.join(box, base)
        else:
            old = path + OLD + (str(n) if n else "")
            if _remove(old):
                return old
    raise Refused(f"Old versions next to {path} could not be deleted.")


def _swap(new: str, path: str, plat: str = "") -> str:
    """Put new at path, the one there moved aside (its new name is returned); as it was if that fails."""
    old = _aside(path, plat or sys.platform)
    os.rename(path, old)
    try:
        os.rename(new, path)
    except OSError:
        os.rename(old, path)
        raise
    return old


def _unpack_linux(archive: str, dest: str) -> None:
    """The program in the release's .tar.gz (its one regular file named tex2ldraw), as dest."""
    import tarfile
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            if m.isfile() and os.path.basename(m.name) == "tex2ldraw":
                with tar.extractfile(m) as src, open(dest, "wb") as f:
                    shutil.copyfileobj(src, f)
                os.chmod(dest, 0o755)
                return
    raise ValueError("The download holds no tex2ldraw program.")


def _unpack_macos(dmg: str, dest: str, run) -> None:
    """The .app in the release's disk image, copied to dest (mounted out of sight, then let go)."""
    mount = tempfile.mkdtemp(prefix="tex2ldraw-dmg-")
    run(["hdiutil", "attach", dmg, "-nobrowse", "-readonly", "-noautoopen", "-mountpoint", mount], check=True,
        capture_output=True)
    try:
        apps = [n for n in sorted(os.listdir(mount)) if n.lower().endswith(".app")]
        if not apps:
            raise ValueError("The download holds no tex2ldraw app.")
        run(["ditto", os.path.join(mount, apps[0]), dest], check=True, capture_output=True)
    finally:
        run(["hdiutil", "detach", mount, "-force"], check=False, capture_output=True)
        _remove(mount)
    # the copy is this app's own download, checked above: no "downloaded from the internet" question
    run(["xattr", "-dr", "com.apple.quarantine", dest], check=False, capture_output=True)


def install(info: dict, report=None, cancelled=None, opener=None, run=subprocess.run, **where) -> str:
    """Replace this app with the release check() found (info): download its file next to the app,
    check it, and swap it in under the app's own name. The path to start (relaunch); the app
    running now goes on from its files moved aside, deleted at the next start (cleanup).
    report(done, total, label). Refused where the app cannot update itself; nothing is changed
    unless the download was whole and right."""
    plat = where.get("plat") or sys.platform
    path = target(**where)
    url, size, sha = str(info.get("download") or ""), info.get("size"), str(info.get("sha256") or "")
    if not DOWNLOADS.match(url):
        raise Refused("The release has no download for this system.")
    if not size or not sha:
        raise Refused("GitHub gives no checksum for this download, so it cannot be checked here.")
    say = report or (lambda done, total, label: None)
    name = str(info.get("name") or "tex2ldraw")
    if plat == "darwin":  # unpacked under the app's own name, out of sight
        new = os.path.join(os.path.dirname(path), STAGE, "new", os.path.basename(path))
        _remove(os.path.dirname(new))
        os.makedirs(os.path.dirname(new))
    else:
        new = path + NEW
        _remove(new)
    work = tempfile.mkdtemp(prefix="tex2ldraw-update-") if plat != "win32" else None
    got = new if plat == "win32" else os.path.join(work, "download")  # Windows: the file is the program
    try:
        download(url, got, int(size), sha, lambda d, t: say(d, t, f"Downloading {name}"), cancelled, opener)
        say(0, 0, "Putting the new version in place…")
        if plat == "darwin":
            _unpack_macos(got, new, run)
        elif plat != "win32":
            _unpack_linux(got, new)
        _swap(new, path, plat)
        if plat == "darwin":  # tell Launch Services about the bundle now at the app's place
            run([LSREGISTER, "-f", path], check=False, capture_output=True)
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode("utf-8", "replace").strip() if isinstance(e.stderr, bytes) else str(e.stderr or "")
        raise RuntimeError(f"{e.cmd[0]} failed: {err or e}") from e
    finally:
        if plat == "darwin":
            _remove(os.path.dirname(new))
            try:
                os.rmdir(os.path.dirname(os.path.dirname(new)))  # the hidden folder, unless the old app is in it
            except OSError:
                pass
        else:
            _remove(new)
        if work:
            _remove(work)
    return path


LSREGISTER = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework"
              "/Support/lsregister")


def relaunch(path: str, args: list[str] | None = None, plat: str | None = None, popen=subprocess.Popen) -> None:
    """Start the app at path as a program of its own (the one running now is about to quit)."""
    plat = plat or sys.platform
    args = list(sys.argv[1:] if args is None else args)
    if plat == "darwin":
        popen(["open", "-n", path, *(["--args", *args] if args else [])])
        return
    # a one-file PyInstaller program started by another: it must unpack itself, not use ours
    env = {k: v for k, v in os.environ.items() if not k.startswith(("_MEIPASS", "_PYI_"))}
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    if plat == "win32":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0x8) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
        popen([path, *args], env=env, close_fds=True, creationflags=flags, cwd=os.path.dirname(path))
    else:
        for k in ("LD_LIBRARY_PATH",):  # the bootloader's own; the user's is kept in <name>_ORIG
            orig = env.pop(k + "_ORIG", None)
            env.pop(k, None)
            if orig is not None:
                env[k] = orig
        popen([path, *args], env=env, close_fds=True, start_new_session=True, cwd=os.path.dirname(path))


def cleanup(tries: int = 20, wait: float = 1.5, **where) -> threading.Thread | None:
    """At start: delete what an update left next to the app (the version moved aside, a download
    cut short). The old version may still be closing, so it is tried for a while, on a thread
    (returned; None when there is nothing to do or the app is not packaged)."""
    try:
        path = target(**where)
    except Refused:
        return None
    folder, base = os.path.split(path)
    try:
        left = [os.path.join(folder, n) for n in os.listdir(folder)
                if n in (base + NEW, STAGE) or re.fullmatch(re.escape(base + OLD) + r"\d*", n)]
    except OSError:
        return None
    if not left:
        return None

    def work():
        todo = left
        for _ in range(tries):
            todo = [p for p in todo if not _remove(p)]
            if not todo:
                return
            time.sleep(wait)
    t = threading.Thread(target=work, daemon=True)
    t.start()
    return t
