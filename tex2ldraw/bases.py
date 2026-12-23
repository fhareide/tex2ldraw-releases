"""Shared base parts: one clean part for every print of a mould LDraw lacks.

A family is all the prints of one mould built from its original geometry (the same OBJ
stem, autoparts.fit_original). Its base is the mould split the way the library splits
69060: the part without its patternable surfaces, and each patternable surface (a patch)
on its own. Every print of the family is then saved against the same base, replacing only
the patches it paints (parts_split.build).

The patches are as small as the prints allow: the triangles of the mould that any print of
the family paints, each print where its UVs put it (a placement set in the UI is ignored), cut
into connected pieces. Pieces too small to matter (anti-aliasing specks) are left out, holes
inside a patch are filled, and the user can leave out prints, patches or single triangles.

A base can be symmetric ("mirror", mirror.py): where LEGO's mesh is nearly the same left
and right, it is rebuilt exactly so (the mirror zone), and the patches there are made
mirror images of each other, so a symmetric print can be written as a half drawn twice. The
patches then count on the rebuilt mesh (mirror_objs).

A base is frozen once made: <settings>/autoparts/bases/<stem>.json. Saved patterns refer to
its subfiles by number, so it only changes when the user rebuilds it (then every print of
the family is saved again). Fits of the mould carry its stamp in their cache key, so a
frozen base cuts their cells along the patch borders (autoparts.fit_original).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os

import cv2
import numpy as np

VERSION = 1
SPECK_PX = 8  # a patch no print paints more texture px of than this is a speck, left out
# ... and one no print covers this share of (its UV triangles' texture px): paint bled past an
# island's edge clips the next triangles (LEGO's atlases bleed on purpose), at most ~12% of them
# on 24111, where the real areas are 54% and more
SPECK_SHARE = 0.2
# ... but not one that holds this much of what a print paints on the mould: thin lines cover little of
# the large triangles they cross (6192's cracks, issue #66: 11%, all of the print), while paint bled
# past an edge is next to nothing of its print (24111, 6329: at most 0.5%)
SPECK_OF_PRINT = 0.02
PADDING = 0.05  # one colour over at least this share of the texture can be atlas padding (without_padding)


def bases_dir() -> str:
    from .autoparts import cache_dir
    return os.path.join(cache_dir(), "bases")


def path(stem: str) -> str:
    return os.path.join(bases_dir(), f"{stem}.json")


def load(stem: str | None) -> dict | None:
    """The frozen base of a mould, or None."""
    if not stem:
        return None
    try:
        with open(path(stem), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if data.get("version") == VERSION and data.get("patch") else None


def missing(stem: str) -> bool:
    """Whether a mould still needs its base made: it has none, or one made on its own came out
    empty (atlas padding could do that before 0.35.0, thin prints before "thin"), which saves every
    print with no faces."""
    data = load(stem)
    return not data or bool(data.get("auto")) and not (data.get("padding") and data.get("thin")) and not any(p >= 0 for ids in data["patch"].values() for p in ids)


def stamp(stem: str | None) -> str | None:
    """What a fit of the mould depends on: the patches of its frozen base (None without one)."""
    data = load(stem)
    if not data:
        return None
    return hashlib.sha1(json.dumps([data["keys"], data["patch"], data.get("mirror")], sort_keys=True)
                        .encode()).hexdigest()[:16]


def mirror_objs(objs: dict, keys: list[str], mirror: dict | None) -> tuple[dict, dict]:
    """(objs with the print objects made symmetric, {key: mirror.Mirrored}) for a base's mirror
    settings {"on", "tol", "force_tol", "plane", "keep": {key: [triangle]}, "force": {key: [triangle]}}
    (the triangles of LEGO's mesh); objs as they are when it is off."""
    if not mirror or not mirror.get("on"):
        return objs, {}
    from . import mirror as mm
    from .geomdump import FaceMesh, joined, object_name
    out, info = dict(objs), {}
    for k in keys:
        m = joined(objs, k)
        r = mm.symmetrize(m.tris, m.uvs, mirror.get("plane"), float(mirror.get("tol", mm.TOL)),
                          (mirror.get("keep") or {}).get(k, ()), (mirror.get("force") or {}).get(k, ()),
                          float(mirror.get("force_tol", mm.FORCE_TOL)))
        out[object_name(k)] = FaceMesh(r.tris, r.uvs, r.uvs)  # both UV sets: "Shell@uv1" reads the same
        info[k] = r
    return out, info


def patch_mirrors(patch: dict, sym: dict) -> dict[int, int]:
    """{patch: the patch that is its mirror image (itself when it is symmetric)} for the patches
    wholly in a symmetric base's mirror zone. patch: {key: patch per triangle}; sym: mirror_objs' info."""
    out = {}
    for k, r in sym.items():
        ids = np.asarray(patch[k])
        for n in set(ids[ids >= 0].tolist()):
            mine = np.flatnonzero(ids == n)
            if (r.side[mine] != 0).all():
                other = set(ids[r.partner[mine]].tolist())
                if len(other) == 1 and -1 not in other:
                    out[int(n)] = int(other.pop())
    return out


def resolve(entries, tris: np.ndarray) -> set[int]:
    """Triangle numbers of edit entries: a number, or a point (the triangle nearest it), so
    edits survive the mesh being rebuilt (a symmetric base)."""
    from .lego_parts import _closest
    out, pts = set(), []
    for e in entries or ():
        if isinstance(e, (int, np.integer)):
            if 0 <= e < len(tris):
                out.add(int(e))
        else:
            pts.append(e)
    if pts and len(tris):
        _, k = _closest(np.asarray(pts, float), tris)
        out |= set(k.tolist())
    return out


def save(stem: str, data: dict) -> dict:
    data = {**data, "version": VERSION, "stem": stem,
            "frozen": datetime.datetime.now().isoformat(timespec="seconds")}
    os.makedirs(bases_dir(), exist_ok=True)
    tmp = path(stem) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(tmp, path(stem))
    return data


def delete(stem: str) -> None:
    try:
        os.remove(path(stem))
    except OSError:
        pass


def placed_alpha(image: str, place: tuple[float, float, float, float] | None) -> np.ndarray:
    """The print's opaque pixels (alpha >= 128, as quantising counts them) where its
    placement puts them, grown by a pixel so the anti-aliased rim counts too."""
    from .palette import load_image
    from .pipeline import place_pattern
    rgb, alpha = load_image(image)
    if place:
        rgb, alpha = place_pattern(rgb, alpha, *place)
    return cv2.dilate((alpha >= 128).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def painted_px(uvs: np.ndarray, opaque: np.ndarray) -> np.ndarray:
    """Opaque texture px under each UV triangle (n, 3, 2), v up."""
    h, w = opaque.shape
    out = np.zeros(len(uvs), int)
    for i, t in enumerate(uvs):
        p = np.c_[t[:, 0] * w, (1 - t[:, 1]) * h]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
        if x1 < x0 or y1 < y0:
            continue
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(mask, [np.round((p - [x0, y0]) * 16).astype(np.int32)], 1, shift=4)
        if not mask.any():  # thinner than a pixel: the pixel it is in
            c = np.clip(np.floor(p.mean(0)).astype(int) - [x0, y0], 0, [x1 - x0, y1 - y0])
            mask[c[1], c[0]] = 1
        out[i] = int((mask.astype(bool) & opaque[y0:y1 + 1, x0:x1 + 1]).sum())
    return out


def without_padding(image: str, place, opaque: np.ndarray, uvs: np.ndarray, share: float = SPECK_SHARE) -> np.ndarray:
    """opaque without the atlas padding some textures carry: one colour laid round every UV island,
    which clips the triangles along all their edges and would join the whole mould into one patch
    (the wolf 6329's 1083681, issue #77). A connected area of one colour is padding when it is
    large, lies mostly off the UV triangles, and covers little of those it touches."""
    from .lego_parts import uv_area
    from .palette import load_image
    from .pipeline import place_pattern
    rgb, alpha = load_image(image)
    if place:
        rgb, alpha = place_pattern(rgb, alpha, *place)
    h, w = opaque.shape
    on = np.zeros((h, w), np.uint8)
    for t in uvs:
        cv2.fillPoly(on, [np.round(np.c_[t[:, 0] * w, (1 - t[:, 1]) * h] * 16).astype(np.int32)], 1, shift=4)
    solid = alpha >= 128
    code = np.where(solid, (np.asarray(rgb).astype(np.int64) >> 3) @ np.array([1024, 32, 1]), -1)
    vals, n = np.unique(code[solid], return_counts=True)
    out = opaque
    for v in vals[n >= PADDING * h * w]:
        _, lab, st, _ = cv2.connectedComponentsWithStats((code == v).astype(np.uint8), connectivity=4)
        for k in np.flatnonzero(st[:, cv2.CC_STAT_AREA] >= PADDING * h * w):
            area = lab == k
            if k == 0 or (area & (on > 0)).sum() * 2 > area.sum():
                continue
            got = painted_px(uvs, area)
            room = uv_area(uvs) * w * h
            if got.sum() < share * room[got > 0].sum():
                # with its anti-aliased rim, but not where another colour is
                rim = cv2.dilate(area.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                other = cv2.dilate((solid & ~rim).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                out = out & (~rim | other)
    return out


_PAINTED: dict = {}  # (image, its mtime, placement, UVs) -> painted_px, so a draft redoes only what changed


def painted(image: str, place, uvs: np.ndarray) -> np.ndarray:
    """painted_px of a print placed by place ([x, y, s, sy] or None), cached."""
    key = (image, os.path.getmtime(image), tuple(place) if place else None,
           hashlib.sha1(np.ascontiguousarray(uvs, np.float64).tobytes()).hexdigest())
    if key not in _PAINTED:
        if len(_PAINTED) > 512:
            _PAINTED.clear()
        _PAINTED[key] = painted_px(uvs, without_padding(image, key[2], placed_alpha(image, key[2]), uvs))
    return _PAINTED[key]


def _edges(tris: np.ndarray) -> dict:
    """{3D edge: triangles on it}, corners rounded so neighbours meet."""
    key = lambda p: (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))
    edges: dict = {}
    for i, t in enumerate(tris):
        for a in range(3):
            e = frozenset((key(t[a]), key(t[(a + 1) % 3])))
            if len(e) == 2:
                edges.setdefault(e, []).append(i)
    return edges


def _components(sel: np.ndarray, edges: dict) -> np.ndarray:
    """Component number per selected triangle (sharing an edge), -1 elsewhere."""
    up = {int(i): int(i) for i in np.flatnonzero(sel)}

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    for tris in edges.values():
        on = [t for t in tris if sel[t]]
        for j in on[1:]:
            up[find(j)] = find(on[0])
    out = np.full(len(sel), -1)
    roots: dict = {}
    for i in up:
        out[i] = roots.setdefault(find(i), len(roots))
    return out


def _area(tris: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2


def compute(objs: dict, keys: list[str], prints: list[dict], speck_px: int = SPECK_PX,
            edits: dict | None = None, mirror: dict | None = None, speck_share: float = SPECK_SHARE) -> dict:
    """A draft base for a mould's print objects (keys, as its spec's faces name them).

    prints: [{"texture", "path", "place": [x, y, s, sy] or None, "used": bool}]; prints not
    used still get their painted triangles counted, so the page can show what leaving
    them out costs. edits: {key: {"add": [...], "remove": [...]}}, triangles by number or by a
    point on them (resolve). mirror: symmetric base settings (mirror_objs); the patches are
    then on the rebuilt mesh, and made mirror images of each other in its mirror zone.
    speck_px / speck_share: a patch no print paints more texture px of, or covers this share of
    its triangles' texture px, is a speck and left out (unless added by hand); the share does not
    count against a patch with SPECK_OF_PRINT of all that a print paints on the mould.

    Returns {"keys", "prints" (without paths, each with "tris": {key: painted triangles},
    "px": the opaque px it paints on the mould, "outside": those off the base), "hits" ({key: prints painting each
    triangle}), "patch" ({key: patch number per triangle, -1 off the base}), "patches"
    ([{"key", "tris", "area", "px", "prints", "kept" (added by hand, all of it), "mirror": its
    mirror image's number (itself when symmetric) or None}], largest first), "speck_px",
    "speck_share", "edits", "share" (the base's share of the
    mould's area), "mirror" (the settings) and "zone" ({key: {"side", "partner", "share",
    "plane"}} of the rebuilt mesh, when symmetric)}."""
    from PIL import Image
    from .geomdump import joined
    from .lego_parts import uv_area
    edits = edits or {}
    objs, sym = mirror_objs(objs, keys, mirror)
    meshes = {k: joined(objs, k) for k in keys}
    uv = {k: uv_area(m.uvs) for k, m in meshes.items()}
    flat = {k: a * 512 * 512 < 1e-6 for k, a in uv.items()}  # no texture: never printed
    px = {k: [] for k in keys}
    size = []  # texture px of each used print, for the share of a patch it covers
    out_prints = []
    for p in prints:
        rec = {k: v for k, v in p.items() if k != "path"}
        rec["tris"] = {}
        try:
            got = {k: painted(p["path"], p.get("place"), m.uvs).copy() for k, m in meshes.items()}
            w, h = Image.open(p["path"]).size
        except OSError:
            continue
        if p.get("used", True):
            size.append(w * h)
        for k, m in meshes.items():
            n = got[k]
            n[flat[k]] = 0
            if p.get("used", True):
                px[k].append(n)
            rec["tris"][k] = np.flatnonzero(n).tolist()
            rec.setdefault("_px", {})[k] = n
        rec["px"] = int(sum(n.sum() for n in rec["_px"].values()))
        out_prints.append(rec)
    whole = np.array([p["px"] for p in out_prints if p.get("used", True)])  # as px[k]'s rows
    hits, patch, patches, total, on_area = {}, {}, [], 0.0, 0.0
    for k, m in meshes.items():
        n = len(m.tris)
        stack = np.array(px[k]) if px[k] else np.zeros((0, n), int)
        hit = (stack > 0).sum(0) if len(stack) else np.zeros(n, int)
        hits[k] = hit.tolist()
        sel = hit > 0
        e = edits.get(k) or {}
        added, removed = resolve(e.get("add"), m.tris), resolve(e.get("remove"), m.tris)
        sel[list(added)] = True
        sel[list(removed)] = False
        sel &= ~flat[k]
        edges = _edges(m.tris)
        comp = _components(sel, edges)
        for c in range(comp.max() + 1):  # specks: no print paints more than speck_px and enough of the patch
            mine = comp == c
            got = stack[:, mine].sum(1)
            cover = got / np.maximum(uv[k][mine].sum() * np.asarray(size, float), 1e-9) if len(got) else got
            speck = not ((got > speck_px) & ((cover >= speck_share) | (got >= SPECK_OF_PRINT * whole))).any()
            if speck and not set(np.flatnonzero(mine)) & added:
                sel[mine] = False
        # holes: a plain piece bordered by the base alone (no open edge), smaller than what borders it
        rest = _components(~sel & ~flat[k], edges)
        area = _area(m.tris)
        for c in range(rest.max() + 1):
            mine = rest == c
            border = [tris for tris in edges.values() if any(mine[t] for t in tris)]
            nb = {t for tris in border for t in tris if not mine[t]}
            closed = all(len(tris) > 1 for tris in border) and all(sel[t] for t in nb)
            if nb and closed and area[mine].sum() < area[list(nb)].sum() and not removed & set(np.flatnonzero(mine)):
                sel[mine] = True
        if k in sym:  # in the mirror zone, what is on the base on one side is on the other too
            r = sym[k]
            z = r.side != 0
            sel[r.partner[sel & z]] = True
            gone = np.array(sorted(removed), int)  # taken out by hand: on both sides
            gone = gone[z[gone]] if len(gone) else gone
            sel[gone] = False
            sel[r.partner[gone]] = False
            sel &= ~flat[k]
        comp = _components(sel, edges)
        patch[k] = comp
        total += area.sum()
        on_area += area[sel].sum()
        for c in range(comp.max() + 1):
            mine = comp == c
            patches.append({"key": k, "local": c, "tris": int(mine.sum()), "area": float(area[mine].sum()),
                            "kept": set(np.flatnonzero(mine)) <= added,  # every triangle added by hand
                            "px": int(stack[:, mine].sum()) if len(stack) else 0,
                            "prints": [p["texture"] for p in out_prints if p["_px"][k][mine].any()],
                            "_mask": mine})
    patches.sort(key=lambda p: -p["area"])
    numbered = {k: np.full(len(meshes[k].tris), -1) for k in keys}
    for i, p in enumerate(patches):
        numbered[p["key"]][p.pop("_mask")] = i
        p.pop("local")
        p["number"] = i
    for p in out_prints:
        _px = p.pop("_px")
        p["outside"] = int(sum(v[numbered[k] < 0].sum() for k, v in _px.items()))
    pairs = patch_mirrors(numbered, sym)
    for p in patches:
        p["mirror"] = pairs.get(p["number"])
    zone = {k: {"side": r.side.tolist(), "partner": r.partner.tolist(), "share": r.share, "plane": r.plane}
            for k, r in sym.items()}
    return {"keys": list(keys), "prints": out_prints, "hits": hits,
            "patch": {k: v.tolist() for k, v in numbered.items()}, "patches": patches,
            "speck_px": speck_px, "speck_share": speck_share, "edits": edits, "share": float(on_area / total) if total else 0.0,
            "mirror": mirror if mirror and mirror.get("on") else None, "zone": zone}
