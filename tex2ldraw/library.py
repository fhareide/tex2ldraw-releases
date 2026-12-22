"""Where the LDraw library's files come from: folders, or the zips library.ldraw.org ships.

The library is the official one (a folder with LDConfig.ldr, parts and p, or
complete.zip, whose files sit in an "ldraw/" folder) and, after it, the unofficial
parts (Parts Tracker files: a folder with parts and p, or ldrawunf.zip, whose files
sit at its top). Unofficial parts are found in, in this order:

- the "unofficial_dir" setting (a folder or a zip);
- an "unofficial" folder inside the library (LDraw's own convention), or in the zip;
- ldrawunf.zip in the library folder or next to complete.zip (only without the setting);
- last, the one Settings' "Download latest" keeps next to the settings (downloaded()).

The download never changes the settings or touches the user's own files: it is only ever
that one file, each download replacing the one before.

A folder setting that holds no library but complete.zip (say ~/Documents) uses the zip.
The official library is searched first, so an unofficial file never hides an official one.

A file in a zip has a path as if the zip were a folder (".../complete.zip/ldraw/parts/3001.dat"),
so dirname and basename work on it like on any other path; read_text reads both kinds.
Zip lookups ignore case, as LDraw names do.
"""
from __future__ import annotations

import os
import threading
import time
import zipfile
from dataclasses import dataclass

from . import config

OFFICIAL = ("", "parts", os.path.join("parts", "s"), "p", os.path.join("p", "48"))
UNOFFICIAL = ("parts", os.path.join("parts", "s"), "p", os.path.join("p", "48"))
COMPLETE_ZIP = "complete.zip"
UNOFFICIAL_ZIP = "ldrawunf.zip"
RECHECK = 5.0  # seconds between looks at whether a zip was replaced


def _norm(rel: str) -> str:
    """A path inside a source as a zip names it: "/" separated, lower case."""
    return "/".join(p for p in rel.replace("\\", "/").split("/") if p and p != ".").lower()


class _Zip:
    """An open zip: its members by lower-case name, and its folders' entries."""

    def __init__(self, path: str):
        st = os.stat(path)
        self.path, self.sig = path, (st.st_mtime, st.st_size)
        self.zf = zipfile.ZipFile(path)
        self.lock = threading.Lock()
        self.members: dict[str, str] = {}
        self.dirs: dict[str, list[str]] = {}  # the files right in each folder
        self.folders: set[str] = set()  # every folder, with the ones holding only folders
        for m in self.zf.namelist():
            if m.endswith("/"):
                continue
            low = m.lower()
            self.members[low] = m
            d, _, name = m.rpartition("/")
            self.dirs.setdefault(d.lower(), []).append(name)
            while d and d.lower() not in self.folders:
                self.folders.add(d.lower())
                d = d.rpartition("/")[0]

    def read(self, member: str) -> str:
        with self.lock:
            return self.zf.read(member).decode("utf-8", errors="replace")


_zips: dict[str, _Zip] = {}
_zips_lock = threading.Lock()


def _open_zip(path: str, check: bool = False) -> _Zip:
    """The zip, opened once; check: open it again if the file changed (sources() does, now and then)."""
    path = os.path.abspath(path)
    with _zips_lock:
        z = _zips.get(path)
        if z is not None and check:
            st = os.stat(path)
            z = z if z.sig == (st.st_mtime, st.st_size) else None
        if z is None:
            z = _zips[path] = _Zip(path)
        return z


def close_zip(path: str) -> None:
    """Let go of a zip opened before, so a new download can take its place (Windows won't
    replace a file that is open)."""
    with _zips_lock:
        z = _zips.pop(os.path.abspath(path), None)
    if z is not None:
        with z.lock:
            z.zf.close()


@dataclass(frozen=True)
class Source:
    """One place files come from: a folder, or a folder inside a zip (base "ldraw/", "", ...)."""
    root: str            # the folder, or the zip file
    base: str = ""       # inside a zip: the folder the library's files are in, "" or ending in "/"
    search: tuple[str, ...] = OFFICIAL
    unofficial: bool = False
    is_zip: bool = False

    def find(self, rel: str) -> str | None:
        """The path of rel (e.g. "parts/3001.dat") in this source, None when it has none."""
        if self.is_zip:
            z = _open_zip(self.root)
            m = z.members.get(_norm(self.base + rel))
            return os.path.join(z.path, *m.split("/")) if m else None
        p = os.path.join(self.root, rel)
        if os.path.isfile(p):
            return p
        low = os.path.join(self.root, rel.lower())
        return low if os.path.isfile(low) else None

    def listdir(self, rel: str) -> list[str]:
        if self.is_zip:
            return list(_open_zip(self.root).dirs.get(_norm(self.base + rel), ()))
        try:
            return os.listdir(os.path.join(self.root, rel))
        except OSError:
            return []

    def isdir(self, rel: str) -> bool:
        if self.is_zip:
            return _norm(self.base + rel) in _open_zip(self.root).folders
        return os.path.isdir(os.path.join(self.root, rel))

    def stamp(self) -> float:
        """Changes when the source's files do: the zip's time, or its parts folder's."""
        try:
            if self.is_zip:
                return os.path.getmtime(self.root)
            return max(os.path.getmtime(os.path.join(self.root, d)) for d in ("parts", "p")
                       if os.path.isdir(os.path.join(self.root, d)))
        except (OSError, ValueError):
            return 0.0

    def label(self) -> str:
        """The folder's or zip's name, for the settings: "complete.zip", "ldrawunf.zip", "unofficial"."""
        name = os.path.basename(self.root.rstrip("/\\")) or self.root
        return f"{name}/unofficial" if self.is_zip and self.base.endswith("unofficial/") else name


def zip_base(path: str) -> str | None:
    """The folder in a zip that holds the library (has parts or p): "ldraw/" in complete.zip,
    "" in ldrawunf.zip; the shallowest one. None when the zip holds no LDraw files."""
    try:
        dirs = _open_zip(path, check=True).dirs
    except (OSError, zipfile.BadZipFile):
        return None
    found = [d[:-len(sub)] for d in dirs for sub in ("parts", "p") if d == sub or d.endswith("/" + sub)]
    found = [b for b in found if not b.rstrip("/").endswith("unofficial")] or found
    return min(found, key=lambda b: (b.count("/"), b)) if found else None


def _source(path: str, search: tuple[str, ...], unofficial: bool) -> Source | None:
    """The source a setting names: a folder, a zip, or a folder holding only complete.zip."""
    if not path:
        return None
    if os.path.isfile(path):
        base = zip_base(path)
        return None if base is None else Source(os.path.abspath(path), base, search, unofficial, True)
    if not os.path.isdir(path):
        return None
    has_files = any(os.path.isdir(os.path.join(path, d)) for d in ("parts", "p"))
    if not unofficial and not has_files and os.path.isfile(os.path.join(path, COMPLETE_ZIP)):
        return _source(os.path.join(path, COMPLETE_ZIP), search, unofficial)
    return Source(path, "", search, unofficial)


def downloaded() -> str:
    """Where Settings' "Download latest" keeps ldrawunf.zip: next to the settings, the same
    file each time, so a new download replaces the old one."""
    return os.path.join(os.path.dirname(config.config_path()), UNOFFICIAL_ZIP)


def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _unofficial_sources(official: Source | None, setting: str, download: str = "") -> list[Source]:
    out = []
    if setting:
        s = _source(setting, UNOFFICIAL, True)
        if s:
            out.append(s)
    if official is not None:
        if official.isdir("unofficial"):  # LDraw's own place for them, in the folder or the zip
            if official.is_zip:
                out.append(Source(official.root, official.base + "unofficial/", UNOFFICIAL, True, True))
            else:
                out.append(Source(os.path.join(official.root, "unofficial"), "", UNOFFICIAL, True))
        if not setting:
            folder = os.path.dirname(official.root) if official.is_zip else official.root
            z = os.path.join(folder, UNOFFICIAL_ZIP)
            if os.path.isfile(z) and (s := _source(z, UNOFFICIAL, True)):
                out.append(s)
    # the download, after the user's own: a part in both comes from theirs
    if download and os.path.isfile(download) and not any(s.is_zip and _same(s.root, download) for s in out):
        if s := _source(download, UNOFFICIAL, True):
            out.append(s)
    return out


_cache: dict = {}
_cache_lock = threading.Lock()


def _signature(*paths: str) -> tuple:
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((p, st.st_mtime if os.path.isfile(p) else 0, st.st_size if os.path.isfile(p) else 0))
        except OSError:
            out.append((p, None, None))
    return tuple(out)


def sources(lib: str | None = None) -> tuple[Source, ...]:
    """The library's sources in search order: official, then unofficial.

    The unofficial setting only goes with the library the settings name: a lib passed
    in for another library (tests, scripts) brings only the unofficial files it holds itself."""
    configured = config.ldraw_dir()
    lib = lib or configured
    mine = os.path.normpath(lib or ".") == os.path.normpath(configured or ".")
    setting = config.get("unofficial_dir") if mine else ""
    download = downloaded() if mine else ""
    key = (lib, setting, download)
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and (now - hit[0] < RECHECK or hit[1] == _signature(*hit[3])):
            if now - hit[0] >= RECHECK:
                _cache[key] = (now, *hit[1:])
            return hit[2]
    official = _source(lib, OFFICIAL, False)
    found = ([official] if official else []) + _unofficial_sources(official, setting, download)
    # what to look at again: the settings' paths, and every zip (a new download replaces it)
    watch = [p for p in (lib, setting, download) if p] + [s.root for s in found if s.is_zip]
    if official and not official.is_zip:
        watch.append(os.path.join(official.root, UNOFFICIAL_ZIP))
    out = tuple(found)
    with _cache_lock:
        _cache[key] = (now, _signature(*watch), out, tuple(watch))
    return out


def reset() -> None:
    """Forget the sources worked out (the settings changed)."""
    with _cache_lock:
        _cache.clear()


def find(name: str, lib: str | None = None, extra_dirs: tuple[str, ...] = ()) -> str | None:
    """The path of an LDraw file a part names ("3001.dat", "s\\3001s01.dat", "48\\4-4disc.dat"),
    searched like LDraw does: the extra folders (with their own unofficial folder), the official
    library, then the unofficial parts."""
    name = name.replace("\\", os.sep).replace("/", os.sep).strip()
    extra = [Source(d, "", OFFICIAL + tuple(os.path.join("unofficial", s) for s in UNOFFICIAL)) for d in extra_dirs]
    for src in extra + list(sources(lib)):
        for d in src.search:
            p = src.find(os.path.join(d, name) if d else name)
            if p is not None:
                return p
    return None


def listdir(rel: str, lib: str | None = None, unofficial: bool = True) -> list[tuple[str, Source]]:
    """(file name, its source) in a library folder ("parts", "parts/s", "p", "p/48") across the
    sources, official first; a name may come more than once."""
    return [(n, s) for s in sources(lib) if unofficial or not s.unofficial for n in s.listdir(rel)]


def read_text(path: str) -> str:
    """A library file's text, from a folder or from inside a zip."""
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    head, rest = path, []
    while True:
        head, tail = os.path.split(head)
        if not tail:
            raise FileNotFoundError(path)
        rest.insert(0, tail)
        if os.path.isfile(head):
            z = _open_zip(head)
            m = z.members.get("/".join(rest).lower())
            if m is None:
                raise FileNotFoundError(path)
            return z.read(m)


def first_line(path: str) -> str:
    """A file's first line (an LDraw file's title), "" when it can't be read."""
    try:
        text = read_text(path)
    except OSError:
        return ""
    return text.split("\n", 1)[0].rstrip("\r")


def ok(lib: str | None = None) -> bool:
    """Whether lib is an LDraw library: LDConfig.ldr and a parts folder."""
    official = next((s for s in sources(lib) if not s.unofficial), None)
    return bool(official) and official.find("LDConfig.ldr") is not None and official.isdir("parts")


def is_unofficial(path: str) -> bool:
    """Whether path holds unofficial parts: a folder or zip with parts or p."""
    s = _source(path, UNOFFICIAL, True)
    return s is not None and (s.isdir("parts") or s.isdir("p"))


def stamp(lib: str | None = None) -> float:
    """Changes when any of the library's sources do."""
    return max((s.stamp() for s in sources(lib)), default=0.0)


def describe(lib: str | None = None) -> tuple[str, str, int]:
    """(the official library, the unofficial parts) in a few words each, for the settings,
    and how many unofficial parts there are."""
    found = sources(lib)
    official = next((s for s in found if not s.unofficial), None)
    unof = [s for s in found if s.unofficial and s.isdir("parts")]
    lib_msg = (f"LDraw library found ({official.label()})" if official.is_zip else "LDraw library found") \
        if ok(lib) else "No LDConfig.ldr and parts folder here (a folder or complete.zip)"
    n = 0
    if unof:
        n = len({f.lower() for s in unof for f in s.listdir("parts") if f.lower().endswith(".dat")})
        dl = downloaded()

        def name(s: Source) -> str:
            # a zip's date: the Parts Tracker changes every day, so an old one misses new parts
            label = "downloaded " + s.label() if s.is_zip and _same(s.root, dl) else s.label()
            return label + (time.strftime(", %d %b %Y", time.localtime(s.stamp())) if s.is_zip else "")
        unof_msg = f"{n:,} unofficial parts ({'; '.join(name(s) for s in unof)})"
    else:
        unof_msg = "Optional: the Parts Tracker's unofficial parts (a folder or ldrawunf.zip)"
    return lib_msg, unof_msg, n
