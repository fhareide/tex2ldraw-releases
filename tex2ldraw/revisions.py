"""Mesh revisions: LEGO reworks a mould's mesh now and then, sometimes with a new texture layout.

A print is laid out for the revision it was made with. On another one's mesh it lands in the
wrong places when the layout changed in between (87610, a helmet: prints for revision L on the
mesh of revision F). The OBJ of a mould (<stem>.obj) is of one revision, the first one fetched;
prints of a revision laid out differently get a mesh of their own, <stem>-rev<x>.obj, and are
fitted as a design of their own, <design>-rev<x>: own cells, own shared base, own file names.
Prints of a revision laid out alike stay with the mould's OBJ.

The part index says which revision a print goes on; the user can say otherwise per print
(Change fit). Where the index names none, the print itself tells (guess). Kept in <settings>/autoparts/revisions.json:
  chosen   {"<decoration>_<design>": revision}   the user's
  prints   {"<decoration>_<design>": revision}   the index's, for starts before it is read
  guessed  {"<decoration>_<design>": revision}   by the print, where the index names none
  layouts  {"<stem>": {"<revision>|<revision>": alike}}
"""
from __future__ import annotations

import json
import os
import re
import threading

import numpy as np

from . import autoparts, builder_app, config, geomdump, lego_parts
from .batch import NAME_RE, TILES
from .lego_parts import rev_name, without_rev

OFF = 0.02     # of the texture: a place this far from where the other mesh has it is laid out differently
SHARE = 0.03   # of an object's surface that may be, before the layouts count as different
CUT = 0.5      # of a print at the seams of its mould's own mesh, broken: it may be for another revision
KINDS = ("chosen", "prints", "guessed", "layouts")
_lock = threading.RLock()


# -- what is kept ----------------------------------------------------------
def _path() -> str:
    return os.path.join(autoparts.cache_dir(), "revisions.json")


_read: list = [None, None]  # (path, mtime), data


def _load() -> dict:
    path = _path()
    try:
        mark = (path, os.stat(path).st_mtime_ns)
    except OSError:
        return {k: {} for k in KINDS}
    if _read[0] != mark:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = {}
        _read[:] = [mark, {k: dict(data.get(k) or {}) for k in KINDS}]
    return _read[1]


def _store(kind: str, key: str, value) -> None:
    """Keep one value (None: forget it)."""
    with _lock:
        data = {k: dict(v) for k, v in _load().items()}
        if data[kind].get(key) == value:
            return
        if value is None:
            data[kind].pop(key, None)
        else:
            data[kind][key] = value
        os.makedirs(autoparts.cache_dir(), exist_ok=True)
        with open(_path() + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(_path() + ".tmp", _path())
        _read[:] = [None, None]


# -- the meshes ------------------------------------------------------------
_heads: dict = {}  # OBJ path -> (mtime, its revision)


def mesh_revision(stem: str | None) -> str:
    """The revision of the OBJ on disk, "" when it has none (not from the Builder app)."""
    path = geomdump.obj_path(stem, config.geomdump_dir()) if stem else None
    if not path:
        return ""
    mark = os.stat(path).st_mtime_ns
    if _heads.get(path, (None,))[0] != mark:
        with open(path, encoding="utf-8", errors="replace") as f:
            m = re.match(r"# \w+;(\w+) from the LEGO Builder app", f.readline())
        _heads[path] = (mark, m.group(1) if m else "")
    return _heads[path][1]


def _off(a, b, uv: str) -> float:
    """The share of b's surface whose texture place is not where a has it (0: laid out alike)."""
    ua, ub = getattr(a, uv), getattr(b, uv)
    if ua is None or ub is None:
        return 0.0
    mid = b.tris.mean(1)
    _, k = lego_parts._closest(mid, a.tris)
    t = a.tris[k]
    e1, e2, p = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], mid - t[:, 0]
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    p1, p2 = (p * e1).sum(1), (p * e2).sum(1)
    det = np.maximum(d11 * d22 - d12 * d12, 1e-12)
    w1, w2 = np.clip((d22 * p1 - d12 * p2) / det, 0, 1), np.clip((d11 * p2 - d12 * p1) / det, 0, 1)
    at = ua[k, 0] + w1[:, None] * (ua[k, 1] - ua[k, 0]) + w2[:, None] * (ua[k, 2] - ua[k, 0])
    area = np.linalg.norm(np.cross(b.tris[:, 1] - b.tris[:, 0], b.tris[:, 2] - b.tris[:, 0]), axis=1)
    return float(area[np.linalg.norm(at - ub.mean(1), axis=1) > OFF].sum() / max(area.sum(), 1e-12))


def alike(a: dict, b: dict) -> bool:
    """Whether a print made for the mesh b (geomdump.load_obj) lands in the same places on a."""
    for name, m in b.items():
        if name == "Studs":
            continue
        if name not in a:
            return False
        if max(_off(a[name], m, "uvs"), _off(a[name], m, "uvs1")) > SHARE:
            return False
    return True


# -- which one a print goes on ----------------------------------------------
def key(texture: str) -> str:
    """The print a texture file is of, on its mould: every face of it goes on one mesh."""
    m = NAME_RE.match(os.path.basename(texture))
    return f"{m.group(1)}_{m.group(3)}" if m else ""


def design_in(texture: str) -> str | None:
    m = NAME_RE.match(os.path.basename(texture))
    return m.group(3) if m else None


def may_differ(design: str | None) -> bool:
    """Designs autoparts fits from the Builder app's OBJ. The torso, the head, the tiles and the
    hand-listed parts have mappings of their own that no OBJ on disk changes."""
    from .ldd import design_of
    from .surfaces import HAND_MADE
    return (bool(design) and re.fullmatch(r"\d{8}", design) is not None and design not in TILES
            and design not in HAND_MADE and design_of(design) is None and design not in _listed())


def _listed() -> frozenset:
    return frozenset(s.design for s in lego_parts.SPECS)


def of_print(texture: str, stem: str, wait: bool = False) -> str | None:
    """The revision of the mould the part index has the print on: "" when it does not say, None
    when it is not read yet (wait: read it now)."""
    found = builder_app.texture_moulds(wait)
    if not found:
        return _load()["prints"].get(key(texture))
    revs = found.get(os.path.splitext(os.path.basename(texture))[0].lower(), {}).get(stem, ())
    # one print on several revisions: LEGO uses the same texture on each, so the mould's own will do
    return mesh_revision(stem) if mesh_revision(stem) in revs else max(revs, key=lambda r: (len(r), r), default="")


def _seams(texture: str, path: str, objs: dict) -> tuple[float, float, float]:
    """How a print lies on a mesh: (LDU of it broken at the seams, the share of the print there that
    is, the share of its pixels on the mesh)."""
    faces = {"Paint": texture}
    fobj = autoparts.second_uv_set(autoparts.face_objects(design_in(texture), faces, list(objs)), faces, objs)
    m = geomdump.joined(objs, fobj[0][1])
    broken, printed = autoparts.seam_breaks(path, m.tris, m.uvs)
    return broken, broken / max(printed, 1e-9), autoparts.print_coverage(path, m.uvs)


def guess(texture: str, stem: str) -> str:
    """The revision a print is for where the part index names none (issue #67): that of the mould's
    OBJ, unless its seams cut the print up there and clearly less on another revision."""
    have, root = mesh_revision(stem), config.geomdump_dir()
    path = autoparts._texture_path(texture)
    if not path:
        return have
    broken, share, cover = _seams(texture, path, geomdump.load_obj(geomdump.obj_path(stem, root)))
    if broken < autoparts.SEAM_LEAST or share < CUT:
        return have
    best, least = have, share - autoparts.SEAM_CLEAR
    for rev in sorted(set(builder_app.mould_revisions(stem)) - {have}, key=lambda r: (len(r), r), reverse=True):
        try:
            _, s, c = _seams(texture, path, geomdump.load_obj(fetch(stem, rev)))
        except (LookupError, KeyError, IndexError):  # gone, or without the print's surface
            continue
        if s < least and c >= cover / 2:  # one the print mostly misses has no seams to cut it
            best, least = rev, s
    return best


def _pair(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


def design_for(texture: str, wait: bool = False) -> tuple[str | None, bool]:
    """(the design the texture is fitted as, whether that is settled). Not settled: the print may be
    for another mesh, which `settle` finds out; until then it is the design its name says."""
    design = design_in(texture)
    if not may_differ(design):
        return design, True
    if (autoparts.overrides().get(design) or {}).get("stem"):  # the user's OBJ for every print of it
        return design, True
    stem = autoparts.obj_stem(design)
    have = mesh_revision(stem)
    if not have:
        return design, True
    chosen = _load()["chosen"].get(key(texture))
    rev = chosen or of_print(texture, stem, wait)
    if rev == "":  # the index names none
        rev = _load()["guessed"].get(key(texture))
    if rev is None:
        return design, False
    if not rev or rev == have:
        return design, True
    same = None if chosen else _load()["layouts"].get(stem, {}).get(_pair(have, rev))
    if same:
        return design, True
    if (chosen or same is False) and geomdump.obj_path(rev_name(stem, rev), config.geomdump_dir()):
        return rev_name(design, rev), True
    return design, False


def settle(texture: str) -> str | None:
    """The design the texture is fitted as, fetching the mesh of its revision when that is not here
    yet, to compare the two. Raises when it can't be fetched."""
    design, settled = design_for(texture, wait=True)
    if not may_differ(design):
        return design
    stem = autoparts.obj_stem(without_rev(design))
    chosen = _load()["chosen"].get(key(texture))
    rev = chosen or of_print(texture, stem, wait=True) if stem else ""
    if rev and not chosen:
        _store("prints", key(texture), rev)
    if settled:
        return design
    if not rev:
        rev = guess(texture, stem)
        _store("guessed", key(texture), rev)
        design, settled = design_for(texture)
        if settled:
            return design
    path = fetch(stem, rev)
    if not chosen:
        root = config.geomdump_dir()
        same = alike(geomdump.load_obj(geomdump.obj_path(stem, root)), geomdump.load_obj(path))
        with _lock:
            pairs = dict(_load()["layouts"].get(stem, {}))
            _store("layouts", stem, {**pairs, _pair(mesh_revision(stem), rev): same})
        if same:
            return design
    return rev_name(design, rev)


def fetch(stem: str, revision: str) -> str:
    """The OBJ of one revision of a mould, from the Builder app when it is not here yet."""
    return (geomdump.obj_path(rev_name(stem, revision), config.geomdump_dir())
            or builder_app.import_revision(stem, revision))


def choose(texture: str, revision: str | None) -> str | None:
    """The user's mesh revision for a print (None: automatic); the design it is fitted as then."""
    design = design_in(texture)
    if not may_differ(design):
        raise ValueError("this part has one mapping for every revision of its mesh")
    stem = autoparts.obj_stem(design)
    if revision:
        if not re.fullmatch(r"\w+", revision):
            raise ValueError(f"no revision {revision!r}")
        if revision != mesh_revision(stem):
            fetch(stem, revision)  # before it is kept: offline, the print stays as it was
    _store("chosen", key(texture), revision or None)
    return settle(texture)


def listing(texture: str) -> dict:
    """What Change fit offers: {"revisions": [...] newest first, "auto", "chosen", "library": the
    mould's OBJ's}; no revisions when the part has only one mapping, or its OBJ is not LEGO's."""
    design = design_in(texture)
    stem = autoparts.obj_stem(design) if may_differ(design) else None
    have = mesh_revision(stem)
    if not have or (autoparts.overrides().get(design) or {}).get("stem"):
        return {"revisions": []}
    auto = of_print(texture, stem, wait=True) or _load()["guessed"].get(key(texture), "")
    chosen = _load()["chosen"].get(key(texture), "")
    known = {have, auto, chosen} - {""}
    known |= {r for moulds in builder_app.texture_moulds().values() for r in moulds.get(stem, ())}
    try:
        known |= set(builder_app.mould_revisions(stem))
    except Exception as e:  # noqa: BLE001 - offline: the ones known here
        print(f"mesh revisions of {stem}: {e}")
    return {"revisions": sorted(known, key=lambda r: (len(r), r), reverse=True), "auto": auto, "chosen": chosen,
            "library": have}
