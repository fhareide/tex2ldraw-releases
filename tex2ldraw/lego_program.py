"""Running the lego-bridge program and asking it things (lego_wire.py says how they talk)."""
from __future__ import annotations

import atexit
import itertools
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time

from . import config, lego_wire as wire

NAME = "lego-bridge.exe" if sys.platform == "win32" else "lego-bridge"
START_TIMEOUT = 60.0  # the first start of a packaged program is slow under a virus scanner
RETRY = 30.0          # seconds before one that would not start is tried again
CANCEL_POLL = 0.2


class NotStarted(Exception):
    pass


class Stopped(OSError):
    def __init__(self):
        super().__init__("the lego-bridge program stopped before it answered")


def named() -> list[str] | None:
    """The command TEX2LDRAW_LEGO_BRIDGE names: a program, or a whole command line."""
    s = os.environ.get("TEX2LDRAW_LEGO_BRIDGE", "").strip()
    if not s:
        return None
    if os.path.isfile(s):
        return [s, "serve"]
    return [*(a.strip('"') for a in shlex.split(s, posix=sys.platform != "win32")), "serve"]


# from source: where packaging/get_lego_bridge.py puts it, for those with access to it
FETCHED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "packaging", "build")


def installed() -> list[str] | None:
    """The program (its folder, lego-bridge) beside the settings file, shipped with the packaged app, or
    fetched for this copy of the source."""
    places = [os.path.dirname(config.config_path())]
    if getattr(sys, "frozen", False):
        places += [os.path.dirname(sys.executable), getattr(sys, "_MEIPASS", "")]
    else:
        places.append(FETCHED)
    for d in filter(None, places):
        if os.path.isfile(p := os.path.join(d, "lego-bridge", NAME)):
            return [p, "serve"]
    return None


def _env() -> dict:
    env = dict(os.environ)
    if getattr(sys, "frozen", False):  # a packaged program run by another: with its own libraries, not ours
        env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
        for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            old = env.pop(var + "_ORIG", None)
            env.pop(var, None)
            if old:
                env[var] = old
    return env


class Program:
    """One running lego-bridge; started when first asked, and again when it has stopped."""

    def __init__(self, argv: list[str]):
        self.argv = argv
        self._start_lock, self._lock = threading.Lock(), threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._waiting: dict[int, queue.SimpleQueue] = {}
        self._ids = itertools.count(1)
        self._failed: tuple[float, str] | None = None

    def start(self) -> subprocess.Popen:
        with self._start_lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc
            if self._failed and time.monotonic() - self._failed[0] < RETRY:
                raise NotStarted(self._failed[1])
            try:
                proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        env=_env(), creationflags=0x08000000 if sys.platform == "win32" else 0)
                threading.Thread(target=self._read, args=(proc,), daemon=True).start()
                threading.Thread(target=self._log, args=(proc,), daemon=True).start()
                try:
                    hello = self._ask(proc, "hello", {}, timeout=START_TIMEOUT)
                    if hello.get("protocol") != wire.PROTOCOL:
                        raise NotStarted(f"it speaks protocol {hello.get('protocol')}, this program {wire.PROTOCOL}")
                except BaseException:
                    proc.kill()
                    raise
            except (OSError, queue.Empty, NotStarted) as e:
                why = str(e) or "it did not answer"
                self._failed = (time.monotonic(), why)
                print(f"lego-bridge ({self.argv[0]}) would not start: {why}", file=sys.stderr)
                raise NotStarted(why) from None
            self._proc, self._failed = proc, None
            return proc

    def ask(self, method: str, args: dict, events: dict | None = None, cancelled=None):
        return wire.decode(method, self._ask(self.start(), method, args, events, cancelled))

    def _ask(self, proc, method, args, events=None, cancelled=None, timeout=None):
        ident, box = next(self._ids), queue.SimpleQueue()
        self._waiting[ident] = (proc, box)
        try:
            self._send(proc, {"id": ident, "method": method, "args": args})
            told = False
            while True:
                try:
                    msg = box.get(timeout=CANCEL_POLL if cancelled and not told else timeout)
                except queue.Empty:
                    if not cancelled:
                        raise
                    msg = None
                if cancelled and not told and cancelled():
                    self._send(proc, {"cancel": ident})
                    told = True
                if msg is None:
                    continue
                if "event" in msg:
                    if f := (events or {}).get(msg["event"]):
                        try:
                            f(*msg["args"])
                        except BaseException:  # e.g. progress.Cancelled: the caller stops here, so does the program
                            self._send(proc, {"cancel": ident})
                            raise
                    continue
                if "error" in msg:
                    raise wire.decode_error(msg["error"])
                if "result" not in msg:
                    raise Stopped()
                return msg["result"]
        finally:
            self._waiting.pop(ident, None)

    def _send(self, proc, msg: dict) -> None:
        data = json.dumps(msg, ensure_ascii=False).encode("utf-8") + b"\n"
        try:
            with self._lock:
                proc.stdin.write(data)
                proc.stdin.flush()
        except (OSError, ValueError):
            raise Stopped() from None

    def _read(self, proc) -> None:
        for line in proc.stdout:
            try:
                msg = json.loads(line)
                _, box = self._waiting[msg["id"]]
            except (ValueError, KeyError, TypeError):  # not an answer, or nobody waits for it
                continue
            box.put(msg)
        proc.wait()  # stopped: poll() says so from here on
        for p, box in list(self._waiting.values()):
            if p is proc:
                box.put({})

    @staticmethod
    def _log(proc) -> None:
        for line in proc.stderr:
            print(f"lego-bridge: {line.decode('utf-8', 'replace').rstrip()}", file=sys.stderr)

    def close(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.close()  # its sign to end
                proc.wait(timeout=2)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                proc.kill()


def check(argv: list[str]) -> dict:
    """What the program says about itself: whether it has all it needs to read LEGO's files."""
    try:
        r = subprocess.run([*argv[:-1], "check"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=START_TIMEOUT,
                           env=_env(), creationflags=0x08000000 if sys.platform == "win32" else 0)
        said = json.loads(r.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        raise NotStarted(str(e)) from None
    if "result" not in said:
        raise NotStarted(said.get("error", {}).get("message", "its check failed"))
    return said["result"]


_programs: dict[tuple, Program] = {}
_programs_lock = threading.Lock()


def program(argv: list[str]) -> Program:
    with _programs_lock:
        key = tuple(argv)
        if key not in _programs:
            _programs[key] = Program(argv)
            atexit.register(_programs[key].close)
        return _programs[key]
