"""Minimal LDraw library reader: resolve subfiles and flatten to triangles and edge lines.

Flattening also keeps what a viewer needs to draw parts like LDView: the
conditional lines (type 5, for smooth shading and outlines), each triangle's
BFC winding, and which top-level line each triangle came from.

Files come from library.py: the library and the unofficial parts, each a folder or a zip.
"""
from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import config, library


@dataclass
class Flat:
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))   # (n, 3, 3) LDraw coords
    tri_colors: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    lines: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))  # edge lines (type 2)
    line_colors: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    cond: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 3)))   # conditional lines (type 5): p0 p1 c0 c1
    cond_colors: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    tri_winding: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # +1 CCW front, -1 CW front, 0 unknown (no BFC)
    tri_source: np.ndarray = field(default_factory=lambda: np.zeros(0, int))   # index of the top-level line it came from
    line_source: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # ... for each edge line
    cond_source: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # ... for each conditional line
    tri_quad: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # 1, 2: the halves of a quad (cut 0-2), 0: a triangle
    tri_prim: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # it comes from a primitive (a file in p)


def find_file(name: str, lib: str | None = None, extra_dirs: tuple[str, ...] = ()) -> str | None:
    """The path of an LDraw file (in a folder, or inside a zip: read it with read_text)."""
    return library.find(name, lib, extra_dirs)


read_text = library.read_text


_index_lock = threading.Lock()


def _part_index(lib: str) -> tuple[tuple[str, str, str, tuple[str, ...]], ...]:
    """(name without .dat, title, Rebrickable number, BrickLink prints) of every part in the library's parts
    folders, official and unofficial: read once (some seconds for the ~25,000 files, so the
    UI warms it in the background at start)."""
    return _indexed(_index_key(lib))


def _index_key(lib: str) -> tuple:
    """Each of the library's sources with when it last changed: a new ldrawunf.zip in the same
    place makes a new key, and only that source is read again (_source_index keeps the rest)."""
    return tuple((src, src.stamp()) for src in library.sources(lib))


def _indexed(key: tuple) -> tuple[tuple[str, str, str, tuple[str, ...]], ...]:
    with _index_lock:
        return _read_index(key)


KEYWORD_RE = re.compile(r"\bRebrickable\s+([A-Za-z0-9_.-]+)", re.I)
BRICKLINK_RE = re.compile(r"\bBrickLink\s+(\w+p[a-z]*\d\w*)", re.I)  # a print's number: plain moulds are credited by many parts


@lru_cache(maxsize=2)
def _read_index(key: tuple) -> tuple[tuple[str, str, str, tuple[str, ...]], ...]:
    """key: _index_key. A part in an earlier source hides one of the same name in a later one."""
    out = {}
    for src, stamp in key:
        for n, v in _source_index(src, stamp).items():
            out.setdefault(n, v)
    return tuple(sorted((n, *v) for n, v in out.items()))


@lru_cache(maxsize=8)
def _source_index(src, stamp: float) -> dict[str, tuple[str, str, tuple[str, ...]]]:
    """name -> (title, Rebrickable number, BrickLink prints) of the parts in one source (stamp: when it changed)."""
    out = {}
    for f in src.listdir("parts"):
        if not f.lower().endswith(".dat") or f[:-4].lower() in out:
            continue
        path = src.find(os.path.join("parts", f))
        try:
            out[f[:-4].lower()] = _header(read_text(path).splitlines(keepends=True)) if path else ("", "", ())
        except OSError:
            continue
    return out


def _header(lines) -> tuple[str, str, tuple[str, ...]]:
    """(title, Rebrickable number, BrickLink prints) from a part file's header.

    The number is the one a part author credits in a keyword line, "0 !KEYWORDS Rebrickable
    3070bpr0002", which about 9,000 of the library's parts carry. Blank lines run through
    the header, so this reads on to the first geometry line rather than the first non-0 one.
    """
    title, number, prints = "", "", []
    for i, line in enumerate(lines):
        if i == 0:
            title = " ".join(line.strip().removeprefix("0").split())
        elif line[:1] in "12345" or i > 60:
            break
        elif "!KEYWORDS" in line:
            found = KEYWORD_RE.search(line)
            number = number or (found.group(1) if found else "")
            prints += BRICKLINK_RE.findall(line)
    return title, number, tuple(prints)


def forget() -> None:
    """Drop what was read from files by their path (a zip was replaced where it was); the part
    index notices by itself (_index_key)."""
    for f in (sticker_backs, _local):
        f.cache_clear()


@lru_cache(maxsize=2)
def _by_rebrickable(key: tuple) -> dict[str, str]:
    """Rebrickable part number (lower case) -> the library's part for it (key: _index_key)."""
    out = {}
    for name, _title, number, _prints in _indexed(key):
        if number:
            out.setdefault(number.lower(), name)
    return out


@lru_cache(maxsize=2)
def _by_bricklink(key: tuple) -> dict[str, tuple[str, str]]:
    """BrickLink print (lower case) -> (the library's part for it, the Rebrickable number that
    part credits, "" for none). One that credits none goes first (key: _index_key)."""
    out: dict[str, tuple[str, str]] = {}
    for name, title, number, prints in _indexed(key):
        for p in () if title.startswith("~") else prints:
            if p.lower() not in out or out[p.lower()][1] and not number:
                out[p.lower()] = (name, number)
    return out


def part_for_bricklink(number: str, lib: str | None = None) -> tuple[str, str] | None:
    """(the library's part for a BrickLink print, the Rebrickable number it credits or ""), None
    for none. BrickLink files some prints under one number that Rebrickable tells apart, so a part
    that credits another Rebrickable number may or may not be the same print."""
    lib = lib or config.ldraw_dir()
    if not lib or not number:
        return None
    return _by_bricklink(_index_key(lib)).get(number.lower())


def part_for(number: str, lib: str | None = None) -> str | None:
    """The library's part for a Rebrickable part number, None when it ships none.

    An exact identity, asserted by the part's own author, not a guess from its name.
    """
    lib = lib or config.ldraw_dir()
    if not lib or not number:
        return None
    return _by_rebrickable(_index_key(lib)).get(number.lower())


BACK_RE = re.compile(r"^(stickerback\d{3}x\d{3}[a-z]?|\w+b\d\d)\.dat$", re.I)


@lru_cache(maxsize=2)
def sticker_backs(lib: str) -> frozenset[str]:
    """Names (lower case, no .dat) in the official and unofficial parts/s that may be sticker
    backs: stickerback008x041 (flat) and 93273b01 (formed). Only lists the folders."""
    names = [n for n, _ in library.listdir(os.path.join("parts", "s"), lib)]
    return frozenset(m.group(1).lower() for m in map(BACK_RE.match, names) if m)


def search_parts(query: str, limit: int = 30, lib: str | None = None) -> list[tuple[str, str]]:
    """Parts whose name starts with the query, then whose title has every word of it.
    Moved and obsolete stubs (titles "~Moved to", "~Obsolete") are left out."""
    lib = lib or config.ldraw_dir()
    words = query.lower().removesuffix(".dat").split()
    if not lib or not words:
        return []
    parts = [(n, t) for n, t, *_ in _part_index(lib) if not t.startswith("~")]
    by_name = [p for p in parts if p[0].startswith(words[0])] if len(words) == 1 else []
    by_name.sort(key=lambda p: (len(p[0]), p[0]))
    by_title = [p for p in parts if p not in by_name and all(w in p[1].lower() for w in words)]
    return (by_name + by_title)[:limit]


def _parse_line(line: str) -> list:
    t = line.split()
    if len(t) >= 3 and t[0] == "0" and t[1] == "BFC":
        words = [w.upper() for w in t[2:]]
        return [(0, w, None, None) for w in ("NOCERTIFY", "CERTIFY", "INVERTNEXT", "CW", "CCW") if w in words]
    if not t or t[0] not in ("1", "2", "3", "4", "5"):
        return []
    try:
        c = int(t[1])
    except ValueError:
        c = 16
    if t[0] == "1":
        return [(1, c, np.array(list(map(float, t[2:14]))), " ".join(t[14:]))]
    n = {"2": 2, "3": 3, "4": 4, "5": 4}[t[0]]
    return [(5 if t[0] == "5" else n, c, np.array(list(map(float, t[2:2 + 3 * n]))).reshape(n, 3), None)]


def _parse_lines(text: str):
    """(type, colour, numbers, subfile name) for every geometry line, and BFC meta lines as (0, word, None, None)."""
    return [x for line in text.splitlines() for x in _parse_line(line)]


def _subfile_info(name: str, lib: str | None, extra_dirs: tuple[str, ...]) -> tuple[str, bool]:
    """(title, is a primitive: lives in p or p/48)."""
    try:
        p = find_file(name, lib, extra_dirs)
    except Exception:  # noqa: BLE001 - no library set up
        p = None
    if p is None:
        return "", False
    prim = os.path.basename(os.path.dirname(p)).lower() == "p" or \
        os.path.basename(os.path.dirname(os.path.dirname(p))).lower() == "p"
    first = library.first_line(p).split(maxsplit=1)
    return (first[1].strip() if len(first) == 2 and first[0] == "0" else ""), prim


KIND_LABELS = {3: "Faces", 4: "Faces", 2: "Edges", 5: "Conditional lines", 1: "Primitives"}


def part_tree(text: str, lib: str | None = None, extra_dirs: tuple[str, ...] = ()) -> tuple[list[dict], list[int]]:
    """(nodes, node per top-level item as flatten_text numbers them, -1 for BFC lines).

    The part's lines in the sections its "0 // comment" lines start (before the first one:
    "Base part"). A subfile that is not a primitive is its own node, named by its file and
    title, "(mirrored)" when its matrix mirrors; one drawn both ways (a symmetric part's half)
    goes in "Symmetric half". The rest of a section is a node per kind: its faces, its
    primitives, its edges, its conditional lines.
    Node: {id, section, label, title, count, names (the primitives' files)}."""
    nodes: list[dict] = []
    by_key: dict = {}
    index: list[int] = []
    section = "Base part"
    info: dict = {}
    signs: dict = {}
    for line in text.splitlines():
        for item in _parse_line(line):
            if item[0] == 1:
                signs.setdefault(item[3], set()).add(np.linalg.det(item[2][3:].reshape(3, 3)) < 0)
    for line in text.splitlines():
        t = line.split()
        if len(t) >= 2 and t[0] == "0" and t[1] == "//":
            section = line.split("//", 1)[1].strip() or section
            continue
        for item in _parse_line(line):
            kind = item[0]
            if kind == 0:
                index.append(-1)
                continue
            title, prim = info.setdefault(item[3], _subfile_info(item[3], lib, extra_dirs)) if kind == 1 else ("", False)
            here = section
            if kind == 1 and not prim:
                key = (section, len(nodes))
                label = item[3] + (" (mirrored)" if np.linalg.det(item[2][3:].reshape(3, 3)) < 0 else "")
                if len(signs[item[3]]) == 2:
                    here = "Symmetric half"
            else:
                key = (section, KIND_LABELS[kind])
                label, title = KIND_LABELS[kind], ""
            if key not in by_key:
                by_key[key] = len(nodes)
                nodes.append({"id": len(nodes), "section": here, "label": label, "title": title, "count": 0,
                              "names": []})
            node = nodes[by_key[key]]
            node["count"] += 1
            if kind == 1 and prim and item[3] not in node["names"]:
                node["names"].append(item[3])
            index.append(node["id"])
    return nodes, index


@lru_cache(maxsize=4096)
def _local(path: str) -> tuple:
    """Geometry of one file in its own coords, with colours 16/24 left symbolic."""
    return tuple(_parse_lines(read_text(path)))


@lru_cache(maxsize=8192)
def _in_p(path: str) -> bool:
    """Whether a library file is a primitive: it lives in p, or in a folder of p (p/48, p/8)."""
    d = os.path.dirname(path)
    return os.path.basename(d).lower() == "p" or os.path.basename(os.path.dirname(d)).lower() == "p"


def flatten_text(text: str, color: int = 16, lib: str | None = None,
                 extra_dirs: tuple[str, ...] = (), skip=None) -> Flat:
    """Flatten LDraw text (a whole part) into world triangles/lines.

    Colour 16 is kept as 16 (the part colour) and 24 as 24 (edge colour) so the
    viewer can choose them; nested 16s inherit the referencing line's colour.
    BFC follows the spec: a file is certified by "0 BFC CERTIFY [CW|CCW]",
    winding flips with INVERTNEXT and with mirroring matrices, and a triangle
    has a known winding only if every file above it is certified.
    skip(name) -> True leaves that subfile out (e.g. studs, see STUD_RE).
    """
    tris, tcol, lines, lcol, cond, ccol, wind, src = [], [], [], [], [], [], [], []
    lsrc, csrc, quad, prims = [], [], [], []

    def walk(items, M, col, depth, certified, invert, top, prim=False):
        R, t = M[:3, :3], M[:3, 3]
        local_cert = any(k == 0 and c == "CERTIFY" for k, c, _, _ in items)
        if any(k == 0 and c == "NOCERTIFY" for k, c, _, _ in items):
            local_cert = False
        certified = certified and local_cert
        ccw, invert_next = True, False
        for n, (kind, c, data, sub) in enumerate(items):
            source = n if top is None else top
            if kind == 0:
                if c in ("CW", "CCW"):
                    ccw = c == "CCW"
                elif c == "INVERTNEXT":
                    invert_next = True
                continue
            cc = col if c == 16 else c
            if kind == 1:
                inv, invert_next = invert_next, False
                if depth > 32 or (skip and skip(sub.replace("\\", "/").split("/")[-1])):
                    continue
                p = find_file(sub, lib, extra_dirs)
                if p is None:
                    continue
                x, y, z, a, b, c2, d, e, f, g, h, i = data
                m = np.array([[a, b, c2, x], [d, e, f, y], [g, h, i, z], [0, 0, 0, 1.0]])
                flip = invert ^ inv ^ (np.linalg.det(m[:3, :3]) < 0)
                walk(_local(p), M @ m, cc, depth + 1, certified, flip, source, prim or _in_p(p))
            else:
                w = data @ R.T + t
                if kind == 2:
                    lines.append(w); lcol.append(cc if c != 24 else 24); lsrc.append(source)
                elif kind == 5:
                    cond.append(w); ccol.append(cc if c != 24 else 24); csrc.append(source)
                else:
                    wd = (1 if ccw != invert else -1) if certified else 0
                    if kind == 3:
                        tris.append(w); tcol.append(cc); wind.append(wd); src.append(source); quad.append(0)
                        prims.append(prim)
                    else:
                        tris.extend([w[[0, 1, 2]], w[[0, 2, 3]]]); tcol.extend([cc, cc])
                        wind.extend([wd, wd]); src.extend([source, source]); quad.extend([1, 2])
                        prims.extend([prim, prim])

    walk(tuple(_parse_lines(text)), np.eye(4), color, 0, True, False, None)
    return Flat(np.array(tris).reshape(-1, 3, 3), np.array(tcol, int),
                np.array(lines).reshape(-1, 2, 3), np.array(lcol, int),
                np.array(cond).reshape(-1, 4, 3), np.array(ccol, int), np.array(wind, int), np.array(src, int),
                np.array(lsrc, int), np.array(csrc, int), np.array(quad, int), np.array(prims, bool))


def flatten_part(name: str, lib: str | None = None, skip=None) -> Flat:
    p = find_file(name, lib)
    if p is None:
        raise FileNotFoundError(name)
    return flatten_text(read_text(p), lib=lib, skip=skip)


STUD_RE = re.compile(r"^(stud|stug)", re.I)  # stud primitives and stud groups (stug7-1x2.dat, ...)


def stud_instances(name: str, lib: str | None = None) -> list[np.ndarray]:
    """Triangles of each stud primitive (stud*.dat, stug*.dat) a part references, one (n, 3, 3) array per reference."""
    path = find_file(name, lib)
    if path is None:
        raise FileNotFoundError(name)
    out = []

    def walk(p, M, depth):
        for kind, _, data, sub in _local(p):
            if kind != 1 or depth > 32:
                continue
            sp = find_file(sub, lib)
            if sp is None:
                continue
            x, y, z, a, b, c, d, e, f, g, h, i = data
            m = M @ np.array([[a, b, c, x], [d, e, f, y], [g, h, i, z], [0, 0, 0, 1.0]])
            if STUD_RE.match(sub.replace("\\", "/").split("/")[-1]):
                ref = " ".join(f"{v:.9g}" for v in (*m[:3, 3], *m[:3, :3].ravel()))
                tris = flatten_text(f"1 16 {ref} {sub}", lib=lib).tris
                if len(tris):
                    out.append(tris)
            else:
                walk(sp, m, depth + 1)
    walk(path, np.eye(4), 0)
    return out
