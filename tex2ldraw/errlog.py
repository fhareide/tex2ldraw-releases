"""Error log and problem reports.

Every error the app reports to the page is written to errors.log in the logs folder (next to
the settings file) with its stack trace and the requests that came before it, and the request
that failed is kept whole (its settings and hand-edited vectors are what it takes to replay
it). report_zip packs the logs, the app's version and settings, and the open project with the
textures of the piece being worked on into one zip a user can send with a bug report.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import platform
import sys
import threading
import time
import traceback
import zipfile
from collections import deque

from . import __version__, config

HISTORY = 200  # requests remembered for the log and the report
TRAIL = 25  # of them written with each error
REQUESTS_KEPT = 20  # failed requests kept whole
MAX_STRING = 2000  # longer strings in a logged request (uploaded images) are cut to this
OUTPUT_MAX = 2_000_000  # output.log is started afresh at launch once it is this big

_history: deque = deque(maxlen=HISTORY)
_lock = threading.Lock()
_log: logging.Logger | None = None


def log_dir() -> str:
    return os.path.join(os.path.dirname(config.config_path()), "logs")


def output_log() -> str:
    """Where the packaged app's console output goes (packaging/launcher.py)."""
    path = os.path.join(log_dir(), "output.log")
    os.makedirs(log_dir(), exist_ok=True)
    try:
        if os.path.getsize(path) > OUTPUT_MAX:
            os.replace(path, path + ".1")
    except OSError:
        pass
    return path


def logger() -> logging.Logger:
    """errors.log, rotated at 1 MB with three kept; set up on first use."""
    global _log
    with _lock:
        if _log is None:
            log = logging.getLogger("tex2ldraw.errors")
            log.setLevel(logging.INFO)
            log.propagate = False
            try:
                os.makedirs(log_dir(), exist_ok=True)
                h = logging.handlers.RotatingFileHandler(os.path.join(log_dir(), "errors.log"), maxBytes=1_000_000,
                                                         backupCount=3, encoding="utf-8")
                h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
                log.addHandler(h)
            except OSError:  # a read-only config folder: no log, the app still runs
                log.addHandler(logging.NullHandler())
            _log = log
            log.info("tex2ldraw %s started (Python %s, %s)", __version__, platform.python_version(), platform.platform())
    return _log


def where(e: BaseException) -> str:
    """'mesh.py:527 in ring': the innermost frame of the error's traceback, '' without one."""
    tb = traceback.extract_tb(e.__traceback__)
    return f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno} in {tb[-1].name}" if tb else ""


def message(e: BaseException) -> str:
    """The error as the page shows it: its type, its text and where it happened, so an error
    with no text of its own (StopIteration) still says something a bug report can use."""
    text = f"{type(e).__name__}: {e}".rstrip(": ") if str(e) else type(e).__name__
    at = where(e)
    return f"{text} (at {at})" if at else text


def _trim(v, depth: int = 0):
    """v with long strings cut and deep nesting summarised, for the log."""
    if isinstance(v, str):
        return v if len(v) <= MAX_STRING else v[:MAX_STRING] + f"… [{len(v)} characters]"
    if depth > 12:
        return "…"
    if isinstance(v, dict):
        return {k: _trim(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_trim(x, depth + 1) for x in v]
    return v


def _summary(body) -> str:
    """A request body in a line: its keys, and the image and surface it is about."""
    if not isinstance(body, dict):
        return ""
    keys = ",".join(sorted(body))
    about = [str(body[k]) for k in ("image", "surface", "design", "project_key") if isinstance(body.get(k), str)]
    jobs = body.get("jobs")
    if isinstance(jobs, list):
        about += [f"{j.get('image')}@{j.get('surface')}" + ("+vectors" if j.get("vectors") else "")
                  for j in jobs if isinstance(j, dict)]
    return f"[{keys}] " + " ".join(about)


def record(method: str, path: str, status: int, ms: float, body=None, error: str = "") -> None:
    """Remember one request (the page's actions, as the server sees them)."""
    with _lock:
        _history.append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "method": method, "path": path,
                         "status": status, "ms": round(ms), "about": _summary(body), "error": error})


def history() -> list[dict]:
    with _lock:
        return list(_history)


def error(e: BaseException, method: str = "", path: str = "", body=None) -> None:
    """Log an error with its stack trace and the requests before it; keep the failed request whole."""
    trail = "\n".join(f"    {h['at']} {h['method']} {h['path']} {h['status']} {h['ms']} ms {h['about']}"
                      + (f" -> {h['error']}" if h["error"] else "") for h in history()[-TRAIL:])
    tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    saved = _save_request(method, path, body) if body is not None else ""
    logger().error("%s %s: %s\n%s  Recent requests:\n%s%s", method, path, message(e), tb, trail or "    (none)",
                   f"\n  Request saved as {saved}" if saved else "")


def client_error(info: dict) -> None:
    """An error in the page itself (a script error, or a request that failed), as the page sent it."""
    info = _trim(info if isinstance(info, dict) else {"message": str(info)})
    logger().error("page: %s\n%s", info.get("message", ""), json.dumps(info, indent=1, ensure_ascii=False))


def _save_request(method: str, path: str, body) -> str:
    """The failed request in requests/, the oldest ones dropped past REQUESTS_KEPT; its file name."""
    d = os.path.join(log_dir(), "requests")
    try:
        os.makedirs(d, exist_ok=True)
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}" \
               f"-{path.strip('/').replace('/', '_') or 'root'}.json"
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            json.dump({"method": method, "path": path, "version": __version__, "body": _trim(body)}, f,
                      ensure_ascii=False)
        for old in sorted(os.listdir(d))[:-REQUESTS_KEPT]:
            os.remove(os.path.join(d, old))
        return name
    except OSError:
        return ""


def system_info() -> dict:
    return {"version": __version__, "python": sys.version, "platform": platform.platform(),
            "machine": platform.machine(), "frozen": bool(getattr(sys, "frozen", False)),
            "made": time.strftime("%Y-%m-%d %H:%M:%S %z"), "settings_file": config.config_path()}


def report_zip(out: str, project=None, item_key: str | None = None, textures: dict[str, str] | None = None,
               extra: dict | None = None, attach: dict[str, object] | None = None) -> str:
    """Write a problem report to out (a .zip): the logs, the version and settings, the requests
    of this session, and the open project (project.json) with the given textures
    ({file name: path}, the piece being worked on). attach: more files, {name: JSON-able value}
    (the page's request for the piece open in it). Returns out."""
    logger().info("problem report written to %s", out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        info = {**system_info(), "project": project.folder if project else None, "item": item_key, **(extra or {})}
        z.writestr("info.json", json.dumps(info, indent=1, ensure_ascii=False))
        z.writestr("history.json", json.dumps(history(), indent=1, ensure_ascii=False))
        try:
            z.writestr("settings.json", json.dumps(config.load(), indent=1, ensure_ascii=False))
        except Exception as e:  # noqa: BLE001 - the report goes out without them
            z.writestr("settings.json", json.dumps({"error": message(e)}))
        d = log_dir()
        for root, _, files in os.walk(d) if os.path.isdir(d) else ():
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.join("logs", os.path.relpath(p, d)))
        old = os.path.join(os.path.dirname(config.config_path()), "tex2ldraw.log")  # before logs/ existed
        if os.path.isfile(old):
            with open(old, "rb") as f:
                f.seek(max(0, os.path.getsize(old) - OUTPUT_MAX))
                z.writestr("logs/tex2ldraw.log", f.read())
        if project is not None and os.path.isfile(project.path):
            z.write(project.path, "project/project.json")
        for name, value in (attach or {}).items():
            z.writestr(name, json.dumps(_trim(value), indent=1, ensure_ascii=False))
        for name, path in (textures or {}).items():
            if path and os.path.isfile(path):
                z.write(path, f"textures/{name}")
    return out
