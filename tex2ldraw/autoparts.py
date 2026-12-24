"""Parts found and fitted on demand: any design with an original geom OBJ, and custom parts.

The hand-listed parts in lego_parts.SPECS are fitted once and stored with the
program. Every other design in the texture folder is handled here, the first
time one of its textures is opened:

- its OBJ is found by design number, or for newer designs (VME_112xxxxx) by
  the item numbers in data/design_items.json;
- each printed face (from the texture names) is matched to the OBJ object that
  carries its UVs: the decoration object named like the texture, else
  the Shell and every Exp_ColorChange_N together (whole-part "Paint" prints,
  laid out over one UV atlas the plain objects share, on whichever of their
  two UV sets the print lands on: see second_uv_set);
- when the LDraw library has the part (same number, with an a-e suffix, or
  where a "~Moved to" stub points), it is fitted like the stored parts: the
  print is cut into the LDraw part and the rest stays library references;
- otherwise the part is built from the original geometry: the shell as plain
  triangles and the print on LEGO's own surface, mapped by its exact UVs.

Each fit keeps a report (entry["fit"]: the candidates tried, their coverage,
and why one was or was not taken) for the UI. The user can override the
choice per design (overrides.json): a named LDraw part is then fitted however
little of the print it takes, or "original" builds it from the OBJ.

Custom parts (an OBJ the user adds, with an optional LDraw part to fit to) go
through the same fitting. Results are cached in the settings folder, so a
part is only fitted once.
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import replace
from functools import lru_cache

import numpy as np

from . import config, lego_parts, progress
from .lego_parts import TEX, PartSpec, _merge_cells, _plain, _shoelace, design_number, real_part, without_rev

ITEMS_DATA = os.path.join(os.path.dirname(__file__), "data", "design_items.json")
MIN_COVER = 0.6  # least share of every print an automatically chosen LDraw part must take
VERSION = 17  # bump to refit cached parts after a fitting change
ORIGINAL_SHARE = 0.1  # of the progress bar for building a part from its OBJ, against 1 per LDraw part tried
PLAIN_OBJECTS = ("Shell", "Exp_ColorChange_1")  # part geometry that can also carry a whole-part print
PLAIN_RE = re.compile(r"^(Shell|Exp_ColorChange_(\d+))$")  # ... and Exp_ColorChange_2, _3 of multi-colour moulds


def plain_objects(names) -> list[str]:
    """The objects a whole-part print is laid out over: the Shell, then Exp_ColorChange_1, 2, ...
    They share one UV atlas (112233, a fish head: eyes on the Shell, fins on _1, mouth on _3)."""
    found = [(m, n) for n in names if (m := PLAIN_RE.match(n))]
    return [n for m, n in sorted(found, key=lambda x: int(x[0].group(2) or 0))]
_lock = threading.Lock()


@lru_cache(maxsize=1)
def items() -> dict:
    try:
        with open(ITEMS_DATA, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def cache_dir() -> str:
    return os.path.join(os.path.dirname(config.config_path()), "autoparts")


def custom_root() -> str:
    """Custom parts live here as OBJ/<name>.obj plus custom.json, like a small original geom folder."""
    return os.path.join(os.path.dirname(config.config_path()), "custom")


def imported_dir() -> str:
    """Images the user imported (Import custom part): kept, so a part made from one can be in a
    project and opened again after a restart, like a texture of the Library."""
    return os.path.join(custom_root(), "images")


def obj_stems(design: str) -> list[str]:
    """OBJ file stems a texture design ID may have: its number, its item numbers, then the
    moulds the Builder app's set models print it on. An LDD design (19...) has its own stem."""
    from .builder_app import texture_designs
    return _stems(design, items(), texture_designs())


def _stems(design: str, known: dict, printed: dict) -> list[str]:
    from .ldd import design_of, obj_stem as ldd_stem
    base = without_rev(design)
    if base != design:  # another revision's mesh of the mould (revisions.py)
        return [s + design[len(base):] for s in _stems(base, known, printed)]
    mould = design_of(design)
    if mould:  # ldd-3626, not 3626: LDD's own geometry of a mould the other sources may have too
        return [ldd_stem(mould)]
    return list(dict.fromkeys([design_number(design)] + known.get(design, {}).get("items", [])
                              + printed.get(design, [])))


def mould_numbers(design: str, stem: str) -> tuple[str, ...]:
    """Other numbers the mould is known by, to try as LDraw parts. LDD lists them per mould,
    so an LDD design has them, and so does any design whose OBJ the user pinned to an LDD one."""
    from .ldd import part_numbers
    return part_numbers(without_rev(design)) or part_numbers(without_rev(stem))


def obj_stem(design: str) -> str | None:
    """The OBJ file stem for a texture design ID, or None when the original geom lacks it.

    Not cached: an OBJ fetched from the Builder app, or a GeomDump folder set in
    the settings, counts at once (obj_path also looks in the Builder app folder).
    """
    from .geomdump import obj_path
    root = config.geomdump_dir()
    return next((s for s in obj_stems(design) if obj_path(s, root)), None)


class ObjLookup:
    """obj_stems and obj_stem for many designs at once (the texture list's thousands): the OBJ
    folders are listed and the set models read when it is made, not again for every design.
    Make one per request, so an OBJ fetched since counts at the next."""

    def __init__(self):
        from .builder_app import texture_designs
        from .geomdump import obj_roots
        self._items, self._printed = items(), texture_designs()
        self._have: set[str] = set()  # normcased, as obj_path's isfile matches them
        for _, r in obj_roots(config.geomdump_dir()):
            try:
                names = os.listdir(os.path.join(r, "OBJ")) if r else ()
            except OSError:  # a folder that is not set or not there yet
                continue
            self._have.update(os.path.normcase(n) for n in names)

    def stems(self, design: str) -> list[str]:
        return _stems(design, self._items, self._printed)

    def stem(self, design: str) -> str | None:
        return next((s for s in self.stems(design) if os.path.normcase(s + ".obj") in self._have), None)


def _moved_to(name: str) -> str | None:
    """The part a "~Moved to 3245c" stub points to, else None."""
    from .ldraw_lib import find_file
    from .library import first_line
    path = find_file(name + ".dat")
    if not path:
        return None
    m = re.match(r"0\s+~Moved\s+to\s+(\S+)", first_line(path).strip(), re.I)
    return m.group(1).removesuffix(".dat") if m else None


def rebrickable_info(design: str) -> dict | None:
    """Rebrickable's entry for a design, with "ldraw_found": its LDraw parts that this library has.

    Not connected: the snapshot shipped with the program, where it knows better than the guess.
    """
    from . import rebrickable
    from .ldraw_lib import find_file
    design = without_rev(design)
    try:
        e = rebrickable.resolve(design)
    except Exception as ex:  # noqa: BLE001 - offline or refused key: fall back to the bundled data
        print(f"Rebrickable lookup for {design} failed: {ex}")
        e = rebrickable.info(design)
    if not e:
        return None
    return dict(e, ldraw_found=[p for p in e.get("ldraw", []) if find_file(p + ".dat")])


def design_name(design: str) -> str | None:
    """Rebrickable's part name when connected (cache only, no network), else the bundled one."""
    from . import rebrickable
    design = without_rev(design)
    e = rebrickable.info(design)
    return (e or {}).get("name") or items().get(design, {}).get("name")


def ldraw_candidates(*stems: str) -> list[str]:
    from .ldraw_lib import find_file
    out = []
    for stem in stems:
        for c in (stem, stem + "b", stem + "c", stem + "a", stem + "d", stem + "e"):
            for _ in range(3):  # follow a renumbered part's stubs
                to = _moved_to(c)
                if not to:
                    break
                c = to
            if c not in out and find_file(c + ".dat"):
                out.append(c)
    return out


def ldraw_title(part: str) -> str:
    """The LDraw part's title (its first line), or "" when the library lacks it. With its spacing
    ("Tile  2 x  4": numbers are padded to sort), which a part made from it carries on (releases #58)."""
    from .ldraw_lib import find_file
    from .library import first_line
    path = find_file(part + ".dat")
    if not path:
        return ""
    return first_line(path).strip().removeprefix("0").strip()


# --- overrides: the user's choice per design --------------------------------------------
# Two sides to a fit, and the user can pin either: `stem` is the OBJ the original geometry
# and the print's UVs come from, `ldraw` the part it is cut into. None on a side means the
# automatic choice (obj_stem and ldraw_candidates respectively).
ORIGINAL = "original"  # ldraw value: build the part from the OBJ, not an LDraw part


def _overrides_path() -> str:
    return os.path.join(cache_dir(), "overrides.json")


NO_TURN = (0, 0, 0)


def _turn(v) -> tuple:
    """A stored turn: quarter turns about X, Y, Z, each 0-3."""
    try:
        return tuple(int(n) % 4 for n in v) if v and len(v) == 3 else NO_TURN
    except (TypeError, ValueError):
        return NO_TURN


def _override(value) -> dict:
    """One stored override. Settings written before the OBJ could be chosen hold the
    LDraw part on its own as a string."""
    if isinstance(value, str):
        return {"ldraw": value or None, "stem": None, "turn": NO_TURN}
    if isinstance(value, dict):
        return {"ldraw": value.get("ldraw") or None, "stem": value.get("stem") or None, "turn": _turn(value.get("turn"))}
    return {"ldraw": None, "stem": None, "turn": NO_TURN}


def overrides() -> dict:
    """{design: {"ldraw": part / ORIGINAL / None, "stem": OBJ stem / None, "turn": (x, y, z)}} the
    user has pinned. turn: quarter turns of the OBJ before it is fitted to the LDraw part."""
    try:
        with open(_overrides_path(), encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    found = {d: _override(v) for d, v in (raw or {}).items()}
    # a mesh revision's own "automatic" counts too: without one it takes the mould's (pins)
    return {d: o for d, o in found.items() if o["ldraw"] or o["stem"] or any(o["turn"]) or without_rev(d) != d}


def pins(design: str) -> dict:
    """What the user has pinned for a design. Prints of another mesh revision (revisions.py) follow
    the mould's LDraw part and turn until they are given their own; the OBJ is the revision's."""
    o = overrides()
    if design in o:
        return o[design]
    return {"ldraw": None, "turn": NO_TURN, **o.get(without_rev(design), {}), "stem": None}


def check_ldraw(design: str, part: str) -> str:
    """The LDraw part name, checked: in the library, and not already another design's."""
    from .ldraw_lib import find_file
    if not find_file(part + ".dat"):
        raise FileNotFoundError(f"{part}.dat is not in the LDraw library")
    other = lego_parts.BY_PART.get(part)
    if other and other.design != without_rev(design):  # a revision's prints are kept apart (real_part)
        raise ValueError(f"{part}.dat is already the part for design {design_number(other.design)}; "
                         "one LDraw part can only carry one design's prints")
    return part


def check_stem(stem: str) -> str:
    """The OBJ stem, checked against the folders obj_path searches."""
    from .geomdump import obj_sources
    if stem not in obj_sources():
        raise FileNotFoundError(f"no OBJ named {stem}.obj in the original geom, Builder app or LDD folders")
    return stem


def set_override(design: str, ldraw: str | None = None, stem: str | None = None,
                 turn=NO_TURN) -> PartSpec | None:
    """Pin a design's fit and refit it. Both sides are set at once, so passing None for one
    puts that side back to automatic; ldraw ORIGINAL builds the part from the OBJ itself.
    turn: quarter turns about X, Y, Z of the OBJ before it is fitted (geomdump.quarter_turns)."""
    ldraw = (ldraw or "").strip().removesuffix(".dat") or None
    stem = (stem or "").strip() or None
    turn = _turn(turn)
    if ldraw and ldraw != ORIGINAL:
        check_ldraw(design, ldraw)
    if stem:
        check_stem(stem)
    o = overrides()
    if ldraw or stem or any(turn) or without_rev(design) != design:
        o[design] = {"ldraw": ldraw, "stem": stem, **({"turn": list(turn)} if any(turn) else {})}
    else:
        o.pop(design, None)
    os.makedirs(cache_dir(), exist_ok=True)
    with open(_overrides_path(), "w", encoding="utf-8") as f:
        json.dump(o, f, indent=1)
    with _lock:
        unregister(design)
    return ensure(design, _FACES.get(design, {}))


def face_objects(design: str, faces: dict[str, str], names: list[str]) -> tuple:
    """((face, OBJ object), ...) for the texture faces {face: example texture file}."""
    out = []
    for face, tex in sorted(faces.items()):
        m = re.match(r"^\d+_\d+_(VME_\d+_.+)\.png$", tex, re.I)
        obj = m.group(1) if m else None
        if obj not in names and obj:  # the OBJ's objects may carry another design number (item OBJs)
            tail = "_" + obj.split("_", 2)[-1]
            obj = next((n for n in names if n.startswith("VME_") and n.endswith(tail)), None)
        if obj not in names:  # a whole-part print: laid out over all of the plain objects' UVs
            obj = "+".join(plain_objects(names)) or (names[0] if names else None)
        if obj:
            out.append((face, obj))
    return tuple(out)


def _texture_path(name: str) -> str | None:
    """A texture file by name, in the folders the UI lists them from."""
    from . import builder_app, ldd
    for d in (config.get("textures_dir"), *builder_app.textures_dirs(), *ldd.textures_dirs()):
        p = os.path.join(d, name) if d else ""
        if p and os.path.isfile(p):
            return p
    return None


def print_coverage(image: str, uvs: np.ndarray, size: int = 256) -> float:
    """The share of a print's opaque pixels that UV triangles (n, 3, 2), v up, cover."""
    from PIL import Image, ImageDraw
    alpha = np.asarray(Image.open(image).convert("RGBA").resize((size, size)))[..., 3] > 0
    if not alpha.any():
        return 0.0
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    for tri in uvs:
        draw.polygon([(u * size, (1 - v) * size) for u, v in tri], fill=1)
    return float((np.asarray(mask, bool) & alpha).sum() / alpha.sum())


SEAM_CLEAR = 0.25  # second_uv_set: one UV set breaks this much less of the print at its seams than the other
SEAM_LEAST = 10.0  # ... of at least this length of broken seam (LDU): the seams decide


def seam_breaks(image: str, tris: np.ndarray, uvs: np.ndarray, samples: int = 8) -> tuple[float, float]:
    """Where a mesh's UV islands meet on the part, how the print carries on across: (broken, printed)
    lengths in LDU. An edge two triangles share on the part but not in the texture is a seam; along
    it the print is read on either side, and it is broken where only one side has print, or they
    have different colours. A print laid out for these UVs runs on across their seams; one laid out
    for another set is cut wherever an island happens to end."""
    from PIL import Image
    tex = np.asarray(Image.open(image).convert("RGBA"), float) / 255
    h, w = tex.shape[:2]

    def read(uv):
        return tex[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
    _, vi = np.unique(np.round(tris, 2).reshape(-1, 3), axis=0, return_inverse=True)
    vi = vi.reshape(-1, 3)
    edges: dict = {}
    for t in range(len(tris)):
        for i in range(3):
            p, q = int(vi[t, i]), int(vi[t, (i + 1) % 3])
            edges.setdefault((min(p, q), max(p, q)), []).append((t, i, p < q))
    along = np.linspace(0.1, 0.9, samples)[:, None]
    broken = printed = 0.0
    for sides in edges.values():
        if len(sides) != 2:
            continue
        ends, pts = [], []
        for t, i, forward in sides:
            p, q = uvs[t, i], uvs[t, (i + 1) % 3]
            if not forward:
                p, q = q, p
            on = p + (q - p) * along
            ends.append((p, q))
            pts.append(on + (uvs[t].mean(0) - on) * 0.12)  # a little inside the triangle, off the island's very edge
        if np.abs(ends[0][0] - ends[1][0]).max() < 1e-4 and np.abs(ends[0][1] - ends[1][1]).max() < 1e-4:
            continue  # the same place in the texture: no seam
        t, i, _ = sides[0]
        step = float(np.linalg.norm(tris[t, i] - tris[t, (i + 1) % 3])) / samples
        c0, c1 = read(pts[0]), read(pts[1])
        o0, o1 = c0[:, 3] > 0.5, c1[:, 3] > 0.5
        bad = (o0 != o1) | (o0 & o1 & (np.abs(c0[:, :3] - c1[:, :3]).max(1) > 0.25))
        printed += step * float((o0 | o1).sum())
        broken += step * float(bad.sum())
    return broken, printed


def uv_sets(image: str, keys: list[str], objs: dict) -> list[str]:
    """keys, each with "@uv1" where the print of the texture file `image` is on that object's second
    UV set (see second_uv_set)."""
    from .geomdump import UV1, joined
    first = print_coverage(image, joined(objs, "+".join(keys)).uvs)
    second = print_coverage(image, joined(objs, "+".join(k + UV1 for k in keys)).uvs)
    picked = []
    for k in keys:
        m = objs[k]
        if m.uvs1 is None:
            picked.append(k)
            continue
        (b0, p0), (b1, p1) = seam_breaks(image, m.tris, m.uvs), seam_breaks(image, m.tris, m.uvs1)
        r0, r1 = b0 / max(p0, 1e-9), b1 / max(p1, 1e-9)
        if abs(r0 - r1) >= SEAM_CLEAR and max(b0, b1) >= SEAM_LEAST:
            picked.append(k + UV1 if r1 < r0 else k)
        else:
            picked.append(k + UV1 if second > first + 0.05 else k)
    return picked


def second_uv_set(fobj: tuple, faces: dict[str, str], objs: dict) -> tuple:
    """fobj with "@uv1" on the objects of a whole-part print that lands on their second UV set.

    A Builder app mesh may carry two UV sets, mostly the same. Where they differ the mould
    uses one for its prints and nothing says which (69962, a dog: UV1, its eyes and nose fall
    between the islands of UV0; 3819_R, an arm: UV0, UV1 is it mirrored), so the example
    texture decides, for each object on its own (112519, a head: the face on UV1, its hair and
    hat on UV0): the set whose seams break clearly less of the print (seam_breaks; 105708, a
    head painted all round, whose two sets cover the texture alike), else the set that puts more
    of the print's opaque pixels on the mesh, all the objects together, by a clear margin.
    """
    out = []
    for face, obj in fobj:
        keys = obj.split("+")
        image = _texture_path(faces.get(face, ""))
        if image and any(objs[k].uvs1 is not None for k in keys if k in objs):
            obj = "+".join(uv_sets(image, keys, objs))
        out.append((face, obj))
    return tuple(out)


def fit_original(spec: PartSpec, objs: dict, base: dict | None = None) -> dict:
    """A part built from the original geometry itself (no LDraw part to fit to).

    Every plain line and print cell keeps the OBJ object it comes from ("common_obj",
    "plain_obj", "fill_obj"; a cell's "parent" indexes the face's "regions"), so a
    multi-colour mould's regions can take their own colours when the part is written
    (region_colors, lego_parts.base_lines).

    base: the mould's frozen shared base (bases.py). A whole-part print on the objects it
    was made for gets cells that never cross a patch border, each with its "patch"; a
    symmetric base also rebuilds those objects symmetric (bases.mirror_objs), and its cells
    never cross the middle either."""
    from .geomdump import joined, object_name
    sides = {}
    if base and base.get("mirror") and any(base.get("keys") == o.split("+") for _, o in spec.faces):
        from .bases import mirror_objs
        objs, info = mirror_objs(objs, base["keys"], base["mirror"])
        sides = {k: r.side for k, r in info.items()}
    printed = {object_name(k) for _, obj in spec.faces for k in obj.split("+")}
    plain_objs = [(k, t) for k, m in objs.items() if not k.startswith("VME_") and k not in printed for t in m.tris]
    common, common_obj = [_plain(t) for _, t in plain_objs], [k for k, _ in plain_objs]
    faces, done = {}, set()
    for i, (face, obj) in enumerate(spec.faces):
        keys = obj.split("+")
        layer = obj.startswith("VME_")  # a decoration layer floats on the shell; shell prints replace it
        patched = _base_patches(base, keys, objs) if not layer else None
        good, good_px, region, fill, fill_obj = [], [], [], [], []
        for r, key in enumerate(keys):
            m = joined(objs, key)
            for i, (t, uv) in enumerate(zip(m.tris, m.uvs)):
                q = np.c_[uv[:, 0] * TEX, (1 - uv[:, 1]) * TEX]
                if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) < 1e-9:
                    continue
                if abs(_shoelace(q)) < 1e-6:  # no texture area: stays plain part colour
                    fill.append(_plain(t)); fill_obj.append(object_name(key))
                else:
                    good.append(t); good_px.append(q)
                    region.append((r, patched[key][i], int(sides[key][i]) if key in sides else 0) if patched else r)
        whole = joined(objs, obj)
        plain = [] if layer or obj in done else [_plain(t) for t in whole.tris]
        plain_obj = [] if not plain else [object_name(k) for k in keys for _ in objs[object_name(k)].tris]
        done.add(obj)
        # cells don't merge across objects (a parent each), so each lies on one colour region
        multi = (len(keys) > 1 or bool(patched)) and not layer
        with progress.share(i / len(spec.faces), (i + 1) / len(spec.faces)):
            if patched:  # cells don't cross a patch border either
                groups = sorted(set(region))
                cells = _merge_cells(good, good_px, parents=[groups.index(g) for g in region])
                for c in cells:
                    c["parent"], c["patch"], _ = groups[c["parent"]]
            else:
                cells = _merge_cells(good, good_px, parents=region if multi else None)
        faces[face] = {"obj": obj, "cells": cells,
                       "plain": plain, "plain_obj": plain_obj, "fill": [] if layer else fill,
                       "fill_obj": [] if layer else fill_obj, "regions": [object_name(k) for k in keys] if multi else [],
                       "triangles": len(good), "coverage": 1.0}
        if patched:
            faces[face]["base"] = spec.dump
    # curved shells shade smoothly in LDView too (the LDraw library parts have these lines)
    from .ldraw_out import conditional_lines
    cond = conditional_lines(common + [line for fd in faces.values() for line in fd["plain"]], max_angle=35.0)
    return {"design": spec.design, "kind": spec.kind, "title": spec.title, "residual": 0.0,
            "common": common + cond, "common_obj": common_obj + [""] * len(cond), "faces": faces, "original": True}


def _base_patches(base: dict | None, keys: list[str], objs: dict) -> dict[str, list[int]] | None:
    """{key: patch per triangle} of a frozen base made for exactly these objects, else None."""
    from .geomdump import object_name
    if not base or base.get("keys") != keys or not all(PLAIN_RE.match(object_name(k)) for k in keys):
        return None
    patch = base.get("patch") or {}
    if any(len(patch.get(k, [])) != len(objs[object_name(k)].tris) for k in keys):
        return None  # made from another version of the OBJ
    return patch


REGION_RE = re.compile(r"^(Shell|Exp_ColorChange_(\d+))$")


def region_colors(image: str) -> dict[str, int]:
    """{OBJ object: LDraw colour} for a print's multi-colour mould: every region whose colour
    is not the element's main one (the Shell's, which stays 16). From the set model's
    materials="1:0,5:0,192:0,106:0" (one LEGO colour per Shell, Exp_ColorChange_1, ...;
    builder_app.texture_materials) through LDConfig's LEGOID comments (colors.lego_colors).
    Empty when the set model is not fetched or the part is one colour."""
    from .builder_app import texture_materials
    from .colors import lego_colors
    mats = texture_materials().get(os.path.basename(image).removesuffix(".png"))
    if not mats or len(set(mats)) < 2:
        return {}
    try:
        ldraw = lego_colors()
    except OSError:
        return {}
    return {f"Exp_ColorChange_{i}": ldraw[m] for i, m in enumerate(mats) if i and m != mats[0] and m in ldraw}


def _fit_best(spec: PartSpec, candidates: list[str], root: str,
              min_cover: float = MIN_COVER) -> tuple[tuple[PartSpec, dict] | None, list[dict]]:
    """(the LDraw part and subdivision that takes the most of the print, or None; every attempt)."""
    best, tried = None, []
    whole = any(PLAIN_RE.match(k.removesuffix("@uv1")) for _, obj in spec.faces for k in obj.split("+"))  # UV atlases need the fine cells
    # Coverage and residual come from the alignment and the cut, which subdividing leaves as
    # they are: the fine cells only score the same, so they are tried when the plain ones fail.
    subs = (3.0,) if whole else (0.0, 3.0)
    for i, part in enumerate(candidates):
        for sub in subs:
            s = PartSpec(spec.design, spec.kind, part, spec.title, spec.faces, subdivide=sub, dump=spec.dump,
                         turn=spec.turn)
            try:
                with progress.share(i / len(candidates), (i + 1) / len(candidates)):
                    entry = lego_parts.fit(s, root)
            except progress.Cancelled:
                raise
            except Exception as e:  # noqa: BLE001 - a candidate that does not fit is just skipped
                tried.append({"part": part, "subdivide": sub, "error": f"{type(e).__name__}: {e}"})
                continue
            covers = {f: fd["coverage"] for f, fd in entry["faces"].items()}
            tried.append({"part": part, "subdivide": sub, "residual": entry["residual"], "coverage": covers})
            cover = min(covers.values())
            score = (round(cover, 2), -entry["residual"])
            if best is None or score > best[0]:
                best = (score, s, entry)
            break
    if best is None or best[0][0] < min_cover:
        return None, tried
    return (best[1], best[2]), tried


def _reason(tried: list[dict], chosen: str | None, cands: list[str], stems: tuple) -> str:
    if chosen:
        return f"Fitted to {chosen}.dat"
    if not cands:
        return f"No LDraw part numbered {' or '.join(dict.fromkeys(stems))} (with or without a-e)"
    ok = [t for t in tried if "coverage" in t]
    if not ok:
        return f"{tried[0]['part']}.dat could not be fitted ({tried[0]['error']})" if tried else "No LDraw part tried"
    t = max(ok, key=lambda t: min(t["coverage"].values()))
    face, c = min(t["coverage"].items(), key=lambda fc: fc[1])
    return f"Best LDraw part {t['part']}.dat takes only {c:.0%} of the {face} print (needs {MIN_COVER:.0%})"


def _spec_json(spec: PartSpec) -> dict:
    return {"design": spec.design, "kind": spec.kind, "part": spec.part, "title": spec.title,
            "faces": [list(f) for f in spec.faces], "subdivide": spec.subdivide, "dump": spec.dump,
            "turn": list(spec.turn)}


def _spec_from(d: dict) -> PartSpec:
    return PartSpec(d["design"], d["kind"], d["part"], d["title"], tuple(tuple(f) for f in d["faces"]),
                    subdivide=d.get("subdivide", 0.0), dump=d.get("dump", ""), turn=_turn(d.get("turn")))


def fit_part(design: str, stem: str, faces: tuple, title: str, root: str, override: str | None = None,
             aliases: tuple[str, ...] = (), prefer: tuple[str, ...] = (), turn: tuple = NO_TURN):
    """(spec, entry) for a design: fitted to an LDraw part when one takes the print, else from the OBJ.

    override: the user's choice, an LDraw part taken however little of the print it
    covers, or ORIGINAL. entry["fit"] says what was tried and why the result was chosen.
    aliases: other numbers the mould is known by (a renumbered part LDraw has no stub for).
    prefer: LDraw parts Rebrickable lists for the design, tried before the guessed candidates.
    """
    from .geomdump import load_obj, obj_path
    kind = "auto" + re.sub(r"\W", "", design.lower())
    spec = PartSpec(design, kind, stem, title, faces, dump=stem, turn=tuple(turn))
    numbers = (without_rev(stem), design_number(design), *aliases)
    tried, found = [], None
    if override == ORIGINAL:
        reason = "Built from the original geometry (your choice)"
    else:
        cands = [override] if override else ldraw_candidates(*numbers)
        first = list(prefer) if not override else []
        cands = [c for c in cands if c not in first]
        # a share of the bar per LDraw part tried, and a smaller one for building it from the OBJ
        # when none takes the print (jumped when one does)
        slots = len(first) + len(cands) + ORIGINAL_SHARE
        if first:
            with progress.share(0, len(first) / slots):
                found, tried = _fit_best(spec, first, root, MIN_COVER)
        if cands and not found:
            with progress.share(len(first) / slots, 1 - ORIGINAL_SHARE / slots):
                found, more = _fit_best(spec, cands, root, 0.0 if override else MIN_COVER)
            tried += more
        reason = _reason(tried, found[0].part if found else None, [*prefer, *cands], numbers)
        if override:
            reason += " (your choice)"
        elif found and found[0].part in prefer:
            reason += " (Rebrickable's LDraw part)"
    if found:
        spec, entry = found
        chosen = spec.part
        spec = replace(spec, part=chosen + design[len(without_rev(design)):])  # real_part gives it back
    else:
        from . import bases
        chosen = None
        with progress.share(0.0 if override == ORIGINAL else 1 - ORIGINAL_SHARE / slots, 1.0,
                            "Building the part from its original geometry"):
            entry = fit_original(spec, load_obj(obj_path(stem, root)), bases.load(stem))
    entry["fit"] = {"tried": tried, "chosen": chosen, "reason": reason,
                    "override": override, "stem": stem, "turn": list(turn)}
    return spec, entry


_FACES: dict = {}  # design -> {face: example texture}, as last passed to ensure (for set_override)


def _protect(part) -> str | None:
    """The part's places kept plain, as a cached fit records them (None: none)."""
    z = lego_parts.PROTECTED.get(str(without_rev(part) or "").lower())
    return json.dumps(z) if z else None


def ensure(design: str, faces: dict[str, str]) -> PartSpec | None:
    """Register a design from the texture folder, fitting it the first time. faces: {face: example texture}."""
    from . import surfaces
    if design in surfaces.HAND_MADE:  # the torso and head have their own surfaces
        return None
    if faces:
        _FACES[design] = faces
    if design in lego_parts.BY_DESIGN:
        return lego_parts.BY_DESIGN[design]
    pinned = pins(design)
    stem = pinned["stem"] or obj_stem(design)  # the user's OBJ wins over the one found by number
    if stem is None:
        return None
    root = config.geomdump_dir()
    if _lock.locked():
        progress.done(0, "Waiting for another part's fit to finish")
    with _lock:
        if design in lego_parts.BY_DESIGN:
            return lego_parts.BY_DESIGN[design]
        from .geomdump import load_obj, obj_path
        path = obj_path(stem, root)
        if path is None:  # a pinned OBJ that has since been deleted
            return None
        progress.done(0, "Reading the LEGO mesh")
        objs = load_obj(path)
        fobj = second_uv_set(face_objects(design, faces, list(objs)), faces, objs)
        if not fobj:
            return None
        from .ldd import design_title
        cache = os.path.join(cache_dir(), f"{design}.json")
        override = pinned["ldraw"]
        aliases = mould_numbers(design, stem)
        # the title is not in the key: it is no part of the fit, and Rebrickable may name
        # the mould better than it did when the fit was cached
        title = (design_name(design) or design_title(without_rev(design)) or design_title(without_rev(stem))
                 or f"Design {design_number(design)}")
        # stem is in the key, so pinning a different OBJ refits on its own
        key = {"version": VERSION, "stem": stem, "faces": [list(f) for f in fobj], "root": os.path.abspath(root),
               "override": override, "aliases": list(aliases)}
        if len(fobj) > 1:  # fitted before prints lying on each other were told apart (issue #85): again
            key["level"] = 1
        if any(pinned["turn"]):
            key["turn"] = list(pinned["turn"])
        from . import bases
        if bases.stamp(stem):  # a frozen shared base cuts the cells along its patches
            key["base"] = bases.stamp(stem)
        if not override:
            progress.done(0, "Asking Rebrickable which LDraw part it is")
        rb = None if override else rebrickable_info(design)
        if not override and not (rb and rb.get("ldraw_found")) and without_rev(stem) != design_number(design):
            # a 112... design filed under its item number (11206842 is 35319): Rebrickable knows that one
            rb = rebrickable_info(stem) or rb
        prefer = tuple(rb.get("ldraw_found") or ()) if rb else ()
        if prefer:  # only connected users' keys change, so cached fits without Rebrickable stay valid
            key["ldraw"] = list(prefer)
        spec = entry = None
        try:
            with open(cache, encoding="utf-8") as f:
                c = json.load(f)
            # a fit made before its part got places kept plain (lego_parts.PROTECTED) is made again
            if c.get("key") == key and c.get("protect") == _protect(c["spec"].get("part")):
                spec, entry = replace(_spec_from(c["spec"]), title=title), c["entry"]
        except (OSError, ValueError, KeyError):
            pass
        if spec is None:
            with progress.share(0.02, 1.0):
                spec, entry = fit_part(design, stem, fobj, title, root, override, aliases, prefer, pinned["turn"])
            os.makedirs(cache_dir(), exist_ok=True)
            with open(cache, "w", encoding="utf-8") as f:
                json.dump({"key": key, "spec": _spec_json(spec), "entry": entry, "protect": _protect(spec.part)},
                          f, separators=(",", ":"))
        register(spec, entry)
        return spec


def register(spec: PartSpec, entry: dict) -> None:
    """Make a fitted part usable everywhere the stored ones are (surfaces, base lines, the UI)."""
    from . import surfaces
    if spec.design in surfaces.HAND_MADE:
        return
    lego_parts.AUTO[spec.part] = entry
    lego_parts.BY_DESIGN[spec.design] = spec
    lego_parts.BY_KIND[spec.kind] = spec
    lego_parts.BY_PART[spec.part] = spec
    surfaces.CURVED_PARTS[spec.design] = (spec.part, {f: f"{spec.kind}-{f.lower()}" for f, _ in spec.faces})
    chosen = (entry.get("fit") or {}).get("chosen")  # no name of its own: the LDraw part's title says what it is
    surfaces.PART_TITLES[spec.part] = (ldraw_title(chosen) or spec.title) if chosen and spec.title.startswith("Design ") \
        else spec.title
    for f, _ in spec.faces:
        surfaces.SURFACES[f"{spec.kind}-{f.lower()}"] = (lambda k=spec.kind, ff=f: lego_parts.surface(k, ff))


def unregister(design: str) -> None:
    """Forget a fitted design (before it is fitted again); stored parts stay."""
    from . import surfaces
    spec = lego_parts.BY_DESIGN.get(design)
    if spec is None or any(s.design == design for s in lego_parts.SPECS):
        return
    lego_parts.AUTO.pop(spec.part, None)
    lego_parts.BY_DESIGN.pop(design, None)
    lego_parts.BY_KIND.pop(spec.kind, None)
    lego_parts.BY_PART.pop(spec.part, None)
    surfaces.CURVED_PARTS.pop(design, None)
    for f, _ in spec.faces:
        surfaces.SURFACES.pop(f"{spec.kind}-{f.lower()}", None)


def fit_report(design: str) -> dict | None:
    """What the fit of a design tried and chose (see fit_part), or None for stored parts.

    "stem"/"source" are the OBJ the original geometry came from; "stem_override" is set
    when the user picked it rather than it being found by number.
    """
    from .geomdump import SOURCES, obj_sources
    spec = lego_parts.BY_DESIGN.get(design)
    entry = lego_parts.AUTO.get(spec.part) if spec else None
    if not entry:
        return None
    fit = entry.get("fit", {})
    stem = fit.get("stem") or spec.dump
    source = obj_sources().get(stem, ("", ""))[0]
    from .revisions import mesh_revision
    return {**fit, "original": bool(entry.get("original")), "stem": stem, "revision": mesh_revision(stem),
            "source": source, "source_name": SOURCES.get(source, ""),
            "stem_override": pins(design)["stem"],
            "turn": list(pins(design)["turn"]),
            "coverage": {f: fd["coverage"] for f, fd in entry["faces"].items()}}


def is_original(part: str) -> bool:
    """Built from the original geometry (no LDraw part): it lives in the OBJ's own frame."""
    return bool(lego_parts.AUTO.get(part, {}).get("original"))


# --- custom parts --------------------------------------------------------------------
def custom_parts() -> list[dict]:
    try:
        with open(os.path.join(custom_root(), "custom.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def custom_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:40] or "custom"


def obj_objects(text: str) -> list[str]:
    names = [line.split(None, 1)[1].strip() for line in text.splitlines() if line.startswith(("o ", "g ")) and len(line.split()) > 1]
    return list(dict.fromkeys(names)) or ["default"]


def in_metres(obj_text: str) -> str:
    """The OBJ in metres, like the GeomDump OBJs. Lego Digital Designer's exports are in
    centimetres (a 1 x 1 brick is 0.8 wide); no part in metres is half a metre across."""
    v = [line.split()[1:4] for line in obj_text.splitlines() if line.startswith("v ")]
    try:
        pts = [[float(x) for x in p] for p in v if len(p) == 3]
    except ValueError:
        return obj_text
    if not pts or max(max(c) - min(c) for c in zip(*pts)) <= 0.5:
        return obj_text
    return "\n".join("v " + " ".join(repr(float(x) / 100) for x in line.split()[1:4]) if line.startswith("v ") else line
                     for line in obj_text.splitlines()) + "\n"


def add_custom(name: str, obj_text: str, faces: list[tuple[str, str]], ldraw: str | None, title: str = "") -> PartSpec:
    """Save a user's OBJ as a custom part and fit it. faces: [(face name, OBJ object), ...]."""
    name = custom_name(name)
    obj_text = in_metres(obj_text)
    os.makedirs(os.path.join(custom_root(), "OBJ"), exist_ok=True)
    with open(os.path.join(custom_root(), "OBJ", name + ".obj"), "w", encoding="utf-8") as f:
        f.write(obj_text)
    from .geomdump import load_obj
    load_obj.cache_clear()
    parts = [p for p in custom_parts() if p["name"] != name]
    parts.append({"name": name, "title": title or name, "faces": [list(f) for f in faces], "ldraw": ldraw or None})
    with open(os.path.join(custom_root(), "custom.json"), "w", encoding="utf-8") as f:
        json.dump(parts, f, indent=1)
    _cached_custom.cache_clear()
    return load_custom(parts[-1])


def set_custom(name: str, ldraw: str | None, obj_text: str | None = None) -> PartSpec:
    """Change a custom part that is there: the LDraw part its print is cut into (None: the mesh
    itself), and, with obj_text, its mesh. The part keeps its name, so what was drawn on its
    prints stays with it (releases #53). The new mesh must have the objects the faces are on."""
    parts = custom_parts()
    p = next((x for x in parts if x["name"] == name), None)
    if p is None:
        raise FileNotFoundError(f"no custom part {name}")
    if obj_text is not None:
        obj_text = in_metres(obj_text)
        have = set(obj_objects(obj_text))
        lack = sorted({k for _, o in p["faces"] for k in o.split("+")} - have)
        if lack:
            raise ValueError(f"the mesh has no object {', '.join(lack)}, which the part's print is on "
                             f"(it has {', '.join(sorted(have))})")
        with open(os.path.join(custom_root(), "OBJ", name + ".obj"), "w", encoding="utf-8") as f:
            f.write(obj_text)
        from .geomdump import load_obj
        load_obj.cache_clear()
    p["ldraw"] = (ldraw or "").strip().removesuffix(".dat") or None
    if p["ldraw"] == ORIGINAL:
        p["ldraw"] = None
    with open(os.path.join(custom_root(), "custom.json"), "w", encoding="utf-8") as f:
        json.dump(parts, f, indent=1)
    _cached_custom.cache_clear()
    return load_custom(p)


@lru_cache(maxsize=64)
def _cached_custom(name: str, faces: tuple, ldraw: str | None, title: str, mtime: float):
    root = custom_root()
    return fit_part("custom-" + name, name, faces, title, root, ldraw or ORIGINAL)


def load_custom(p: dict) -> PartSpec:
    path = os.path.join(custom_root(), "OBJ", p["name"] + ".obj")
    faces = tuple(tuple(f) for f in p["faces"])
    spec, entry = _cached_custom(p["name"], faces, p.get("ldraw"), p.get("title") or p["name"], os.path.getmtime(path))
    register(spec, entry)
    return spec


def load_customs() -> list[PartSpec]:
    out = []
    for p in custom_parts():
        try:
            out.append(load_custom(p))
        except Exception as e:  # noqa: BLE001 - a broken custom part should not stop the app
            print(f"custom part {p.get('name')}: {type(e).__name__}: {e}", flush=True)
    return out
