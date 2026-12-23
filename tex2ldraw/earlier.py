"""Work from before the home page (0.34.0 and older), found so it can be put on the list.

Projects the old app no longer named among its ten latest, and .dat files saved without a project:
those say in a comment which textures they were made from, or have the decoration in their name.
Files are only read here; nothing is moved.
"""
from __future__ import annotations

import os
import re

from . import project
from .lego_parts import design_number

MADE_FROM = re.compile(r"^0 // .*\bpattern from (.+\.\w{3,4})\s*$", re.I | re.M)
NAMED = re.compile(r"^(.+?)p(\d{5,})(?:_(\d+))?\.dat$", re.I)  # the name a print gets by itself: 3626cp1000023.dat
MOST = 5000  # a folder with more parts than this is a parts library, not somebody's work


def _inside(folder: str) -> list[os.DirEntry]:
    try:
        with os.scandir(folder) as it:
            return list(it)
    except OSError:
        return []


def projects(folders) -> list[str]:
    """The project folders among these folders and right inside them."""
    out = []
    for folder in folders:
        for path in [folder] + sorted(e.path for e in _inside(folder) if not e.name.startswith(".")):
            if os.path.isfile(os.path.join(path, project.FILE)) and not any(project._same(path, p) for p in out):
                out.append(os.path.abspath(path))
    return out


def parts(folder: str, textures) -> dict[str, dict]:
    """The prints saved right in a folder: {piece key: {file, title, textures, at}}, the newest file
    of each. textures: the texture files on this computer."""
    pieces: dict = {}
    by_deco: dict = {}
    for t in textures:
        key = project.piece_key(t)
        pieces.setdefault(key, []).append(t)
        m = project.TEX_RE.match(t)
        if m:
            by_deco.setdefault((m.group(1), m.group(2)), {})[key] = m.group(3)
    files = [e for e in _inside(folder) if e.name.lower().endswith(".dat") and e.is_file()]
    if len(files) > MOST:
        return {}
    out: dict = {}
    for e in sorted(files, key=lambda e: e.stat().st_mtime):
        try:
            with open(e.path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        named = [os.path.basename(t) for t in MADE_FROM.findall(text)]
        key = next((project.piece_key(t) for t in named if project.TEX_RE.match(t) or project.piece_key(t) in pieces), None)
        if not key:
            key = _by_name(e.name, by_deco)
        if not key:
            continue
        tex = sorted(set(pieces.get(key, [])) | {t for t in named if project.piece_key(t) == key})
        first = text.split("\n", 1)[0].strip()
        out[key] = {"file": os.path.abspath(e.path), "title": first[2:].strip() if first.startswith("0 ") else "",
                    "textures": tex, "at": e.stat().st_mtime}
    return out


def _by_name(name: str, by_deco: dict) -> str | None:
    """The piece a file is by its name: its decoration's only one, else the one on that mould."""
    m = NAMED.match(name)
    found = by_deco.get((m.group(2), m.group(3) or "0"), {}) if m else {}
    if len(found) > 1:
        mould = re.match(r"\d+", m.group(1))
        found = {k: d for k, d in found.items() if mould and design_number(d) == mould.group()}
    return next(iter(found)) if len(found) == 1 else None
