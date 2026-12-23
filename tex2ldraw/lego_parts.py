"""Printed parts mapped with LEGO's own decoration UVs (the "lego" projection).

For each part below, the LDraw triangles lying on a decoration face of the
GeomDump OBJ become the print surface. Each corner takes its texture
position from the decoration mesh's UVs (nearest triangle, extended across
its plane where LDraw's part is a little larger than the real one), and
triangles that share one flat facet and one affine map are merged into a
single cell. The rest of the part is kept as the base: subfiles without
printed triangles stay references, the others are inlined (partcut.py).

All of this is fitted once by `python -m bench.fit_lego_parts` and stored
in data/lego_parts.json, so nothing is read from GeomDump at run time.
Adding a part is one PartSpec line plus a refit.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from . import progress

DATA = os.path.join(os.path.dirname(__file__), "data", "lego_parts.json")
TEX = 512.0  # cells are stored for a nominal 512 x 512 texture; Surface.scaled stretches them


@dataclass(frozen=True)
class PartSpec:
    design: str              # LEGO design ID as in the texture names (11003817)
    kind: str                # short name, the first half of surface names ("legleft-front")
    part: str                # LDraw part
    title: str               # part title, before " with Pattern"
    faces: tuple             # ((face, GeomDump decoration object, or several joined with "+"), ...)
    tilt_x: float = 0.0      # degrees to turn the GeomDump part about X first, when it is posed differently
    subdivide: float = 0.0   # > 0: map sub-triangles up to this size (LDU), for coarse LDraw meshes over many UV islands
    dump: str = ""           # fit from this design's GeomDump instead (with mirror_x: the other hand)
    mirror_x: bool = False
    turn: tuple = (0, 0, 0)  # quarter turns of the GeomDump part about X, Y, Z (the user's, geomdump.quarter_turns)


SPECS = [
    PartSpec("11003815", "hips", "3815b", "Minifig Hips", (("Front", "VME_11003815_2DP_Front_1"),)),
    PartSpec("11003816", "legright", "3816c", "Minifig Leg Right",
             (("Front", "VME_11003816_2DP_Front_1"), ("Side", "VME_11003816_2DP_Side_1"))),
    PartSpec("11003817", "legleft", "3817c", "Minifig Leg Left",
             (("Front", "VME_11003817_2DP_Front_1"), ("Side", "VME_11003817_2DP_Side_1"))),
    # Arm prints have no decoration object: Exp_ColorChange_1 (lower arm) and Shell (shoulder) share
    # one UV atlas, and a print often crosses the seam between them.
    PartSpec("11003818", "armright", "3818", "Minifig Arm Right", (("Paint", "Exp_ColorChange_1+Shell"),), 40.5, 3.0),
    # The left arm's textures are the right arm's, unmirrored: LEGO maps them with the right arm's UVs on
    # mirrored geometry (3819.obj's own UVs are flipped), as LDraw builds 3819 from 3818.
    PartSpec("11003819", "armleft", "3819", "Minifig Arm Left", (("Paint", "Exp_ColorChange_1+Shell"),), 40.5, 3.0,
             dump="3818", mirror_x=True),
    PartSpec("11098138", "roundtile", "98138", "Tile 1 x 1 Round", (("Top", "VME_11098138_LEG_Top_1"),)),
    PartSpec("11047392", "duplotorso", "47392", "Figure Duplo Adult Torso", (("Front", "VME_11047392_2DP_Front_1"),)),
    PartSpec("11047206", "duplohead", "47206", "Figure Duplo Child Head", (("Front", "VME_11047206_2DP_Front_1"),)),
    PartSpec("11003062", "roundbrick", "3062b", "Brick 1 x 1 Round", (("Front", "VME_11003062_LEG_Front_1"),)),
    PartSpec("11085984", "slope31", "85984", "Slope Brick 31 1 x 2 x 0.667", (("Top", "VME_11085984_LEG_Top_1"),)),
    PartSpec("11075902", "shieldround", "75902", "Minifig Shield Round Bowed", (("Front", "VME_11075902_LEG_Front_1"),)),
    PartSpec("11003846", "shieldtri", "3846", "Minifig Shield Triangular", (("Deko", "VME_11003846_LEG_deko_1"),)),
    PartSpec("11090398", "statuette", "90398", "Minifig Statuette", (("Frontfigure", "VME_11090398_LEG_FrontFigure_1"),)),
    PartSpec("11098223", "duplocurved", "98223", "Duplo Brick 2 x 4 with Curved Top", (("Front", "VME_11098223_2DP_Front_1"), ("Back", "VME_11098223_2DP_Back_1"))),
    PartSpec("11006239", "tailshuttle", "6239", "Tail Shuttle 2 x 6 x 4", (("Right", "VME_11006239_2DP_Right_1"), ("Left", "VME_11006239_2DP_Left_1"))),
    PartSpec("11003004", "brick1x2", "3004", "Brick 1 x 2", (("Front", "VME_11003004_2DP_Front_1"),)),
    PartSpec("11003622", "brick1x3", "3622", "Brick 1 x 3", (("Front", "VME_11003622_2DP_Front_1"),)),
    PartSpec("11003003", "brick2x2", "3003", "Brick 2 x 2", (("Front", "VME_11003003_LEG_Front_1"), ("Back", "VME_11003003_LEG_Back_1"))),
    PartSpec("11003005", "brick1x1", "3005", "Brick 1 x 1", (("Front", "VME_11003005_LEG_Front_1"),)),
    PartSpec("11003245", "brick1x2x2", "3245b", "Brick 1 x 2 x 2 with Inside Axle Holder", (("Front", "VME_11003245_LEG_Front_1"),)),
    PartSpec("11031110", "duplo2x2x2", "31110", "Duplo Brick 2 x 2 x 2", (("Front", "VME_11031110_2DP_Front_1"), ("Back", "VME_11031110_2DP_Back_1"))),
    PartSpec("11076371", "duplo1x2x2", "76371", "Duplo Brick 1 x 2 x 2 with Bottom Tube", (("Front", "VME_11076371_2DP_Front_1"), ("Back", "VME_11076371_2DP_Back_1"))),
    PartSpec("11003437", "duplo2x2", "3437", "Duplo Brick 2 x 2", (("Front", "VME_11003437_2DP_Front_1"), ("Back", "VME_11003437_2DP_Back_1"))),
    PartSpec("11004162", "tile1x8", "4162", "Tile 1 x 8", (("Top", "VME_11004162_LEG_Top_1"),)),
    PartSpec("11006180", "plate4x6", "6180", "Plate 4 x 6 with 12 Studs on Three Edges", (("Top", "VME_11006180_LEG_Top_1"),)),
]
BY_DESIGN = {s.design: s for s in SPECS}
BY_KIND = {s.kind: s for s in SPECS}
BY_PART = {s.part: s for s in SPECS}


def design_number(design_id: str) -> str:
    """GeomDump file stem for a texture design ID: 11003817 -> 3817, 11098138 -> 98138.

    Custom parts ("custom-<name>") have no design number: their name stands in for it.
    """
    if design_id.startswith("custom-"):
        return design_id[len("custom-"):]
    return str(int(without_rev(design_id)[2:]))


# A mould's prints made for another revision of its mesh are a design, an OBJ and a part of their
# own (revisions.py), each named with the revision behind it: 11087610-revl, 87610-revl.obj.
_REV = re.compile(r"-rev[a-z0-9]+$")


def rev_name(name: str, revision: str) -> str:
    return f"{name}-rev{revision.lower()}"


def without_rev(name):
    """The design, OBJ stem or part without its mesh revision."""
    return _REV.sub("", name) if isinstance(name, str) and not name.startswith("custom-") else name


def real_part(part):
    """The LDraw part behind a part name: a revision's prints on the library's 3846 are kept apart as
    "3846-revb". A part built from the original geometry has only its own name, and keeps it."""
    return part if AUTO.get(part, {}).get("original") else without_rev(part)


# --- run time ---------------------------------------------------------------------
AUTO: dict = {}  # parts fitted at run time (autoparts.py), by LDraw part name


@lru_cache(maxsize=1)
def stored() -> dict:
    if not os.path.isfile(DATA):
        return {}
    with open(DATA, encoding="utf-8") as f:
        return json.load(f)


def surface(kind: str, face: str, data: dict | None = None, label: str = "Original projection",
            together: bool = False):
    """The print surface of a face; together: printed with the part's other faces (surfaces.surface_for)."""
    from .surfaces import Cell, Surface
    spec = BY_KIND[kind]
    entry = (data or AUTO.get(spec.part) and AUTO or stored()).get(spec.part)
    if entry is None or face not in entry["faces"]:
        raise KeyError(f"no fitted original projection for {spec.part} {face}; run python -m bench.fit_lego_parts")
    alone = None if together else (entry.get("alone") or {}).get(face)
    fd = (alone or entry)["faces"][face]
    cells = [Cell(np.array(c["poly"], float), np.array(c["affine"], float), bool(c["flip"]), c.get("parent", -1),
                  patch=c.get("patch", -1))
             for c in fd["cells"]]
    extra = {"parents": fd["parents"], "parent_fill": fd["parent_fill"], "subs": fd.get("subs", [])} if "parents" in fd else {}
    if fd.get("regions"):  # an original part's print over several objects: cell.parent is one of these
        extra["regions"] = fd["regions"]
    if fd.get("base"):  # cut along a shared base's patches: cell.patch says which (bases.py)
        extra["base"] = fd["base"]
    return Surface(f"{kind}-{face.lower()}", cells, (int(TEX), int(TEX)), [], label, extra)


def collapse_plain(faces, surface, main_color: int | None = None) -> tuple[list, list[str], list[str]]:
    """(faces to keep, extra lines, lines to take out of the base) for a subdivided surface.

    Subdivided parts (arms) cut each LDraw triangle into many small cells.
    Where every face on a triangle's cells is plain part colour, the
    triangle is written once as it is instead; elsewhere its plain gap
    pieces are added. A subfile whose triangles all stay plain is written
    as its reference again (86500's s02 subpart), and its own lines, which the
    base has while the face is printed, are the ones to take out; not when it shares an edge with
    a triangle written in its cells, which are cut along that edge where the reference is not (a
    T-junction at each cut: releases #65, a mini-doll head's mouth moved off the subfile). A triangle
    whose faces are all one printed colour and cover it is written once too,
    in that colour: the part's own triangle, not the pieces its texture is in.
    """
    parents = surface.extra.get("parents")
    if not parents:
        return faces, [], []
    plain = {16} | ({main_color} if main_color is not None else set())
    printed = set()
    for f in faces:
        if int(f[0]) not in plain:
            printed.add(surface.cells[f[2]].parent)
    whole = _one_colour(faces, surface, parents, printed)
    keep = [f for f in faces if surface.cells[f[2]].parent in printed and surface.cells[f[2]].parent not in whole]
    lines, drop, back = [], [], set()
    key = lambda p: tuple(np.round(np.asarray(p, float), 4))  # noqa: E731
    edges = lambda t: {frozenset((key(t[a]), key(t[(a + 1) % 3]))) for a in range(3)}  # noqa: E731
    cut = set().union(*(edges(parents[i]) for i in printed if i not in whole)) if printed else set()
    for sub in surface.extra.get("subs") or []:
        span = set(range(*sub["tris"]))
        if span and not span & (printed | back) and not any(edges(parents[i]) & cut for i in span):
            back |= span
            lines += sub["ref"]
            drop += sub["lines"]
    for i, t in enumerate(parents):
        if i in back:
            continue
        if i in whole:
            lines.append(_plain(np.array(t), whole[i]))
        elif i in printed:
            lines += surface.extra["parent_fill"].get(str(i), [])
        else:
            lines.append(_plain(np.array(t)))
    return keep, lines, drop


def without(lines: list[str], drop: list[str]) -> list[str]:
    """lines with each of drop taken out once (a subfile's lines written as its reference again)."""
    from collections import Counter
    left = Counter(drop)
    out = []
    for ln in lines:
        if left[ln]:
            left[ln] -= 1
        else:
            out.append(ln)
    return out


def base_lines(part: str, faces: set[str], data: dict | None = None,
               colors: dict[str, int] | None = None) -> list[str]:
    """The part without the printed surfaces of `faces` (other faces stay plain).
    colors: {OBJ object: LDraw colour} for an original part's lines from those objects
    (a multi-colour mould's regions, autoparts.region_colors); the rest stay 16."""
    entry = (data or AUTO.get(part) and AUTO or stored())[part]
    if len(faces) == 1:  # printed alone, over triangles another print takes when both are there
        entry = next((e for f, e in (entry.get("alone") or {}).items() if f.lower() in faces), entry)
    out = _colored(entry["common"], entry.get("common_obj"), colors)
    for face, fd in entry["faces"].items():
        key = "fill" if face.lower() in faces else "plain"
        out += _colored(fd[key], fd.get(key + "_obj"), colors)
        if key == "fill":  # a subfile kept as a reference while the face is plain, without its printed polygons
            out += fd.get("with_print", [])
    return out


def _colored(lines: list[str], objs: list[str] | None, colors: dict[str, int] | None) -> list[str]:
    if not colors or not objs or len(objs) != len(lines):
        return list(lines)
    return [f"{line[:2]}{colors[o]}{line[4:]}" if line.startswith(("3 16 ", "4 16 ")) and o in colors else line
            for line, o in zip(lines, objs)]


def region_faces(faces: list, surface, colors: dict[str, int] | None, main_color: int | None = None) -> list:
    """faces with the part colour (16, or main_color) on a cell of a coloured region taking that
    region's colour (surface.extra["regions"]: the object each cell.parent stands for)."""
    regions = surface.extra.get("regions") if surface is not None and surface.extra else None
    if not colors or not regions:
        return faces
    plain = {16} | ({main_color} if main_color is not None else set())
    out = []
    for f in faces:
        cell = surface.cells[f[2]] if len(f) > 2 and f[2] is not None else None
        name = regions[cell.parent] if cell is not None and 0 <= cell.parent < len(regions) else None
        out.append((colors[name], *f[1:]) if int(f[0]) in plain and name in colors else f)
    return out


# --- fitting (bench/fit_lego_parts.py) -----------------------------------------------
def _closest(points: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(distance, nearest triangle index) from each point to a triangle soup."""
    from .geomdump import _closest_on_tris, tri_index
    if len(tris) > 64 and len(points):  # past a few triangles the index beats trying each
        _, d2, k = tri_index(tris).nearest(points)
        return np.sqrt(d2), k
    A, B, C = tris[:, 0][None], tris[:, 1][None], tris[:, 2][None]
    d = np.empty(len(points)); k = np.empty(len(points), int)
    for i in range(0, len(points), 128):
        _, d2 = _closest_on_tris(points[i:i + 128, None, :], A, B, C)
        k[i:i + 128] = d2.argmin(1)
        d[i:i + 128] = np.sqrt(d2.min(1))
    return d, k


def _normals(tris: np.ndarray) -> np.ndarray:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def uv_area(uvs: np.ndarray) -> np.ndarray:
    """Texture-space area of each triangle's UVs (n, 3, 2)."""
    e1, e2 = uvs[:, 1] - uvs[:, 0], uvs[:, 2] - uvs[:, 0]
    return np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2


def _uv_at(p: np.ndarray, tri: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """UV of p projected onto tri's plane (barycentric, not clamped to the triangle)."""
    e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
    G = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
    b, c = np.linalg.solve(G, [(p - tri[0]) @ e1, (p - tri[0]) @ e2])
    return uv[0] + b * (uv[1] - uv[0]) + c * (uv[2] - uv[0])


def _shoelace(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def _merge_cells(tris: list[np.ndarray], px: list[np.ndarray], tol: float = 1e-4,
                 parents: list[int] | None = None) -> list[dict]:
    """Merge neighbouring triangles into one cell while one affine map still fits them all."""
    from .surfaces import _affine_from
    key = lambda p: tuple(np.round(p, 4))
    edges: dict = {}
    for i, t in enumerate(tris):
        for a in range(3):
            edges.setdefault(frozenset((key(t[a]), key(t[(a + 1) % 3]))), []).append(i)
    flips = [_shoelace(q) > 0 for q in px]
    group = [-1] * len(tris)
    cells = []
    corners = np.vstack(px) if px else np.zeros((0, 2))
    for seed in range(len(tris)):
        if group[seed] >= 0:
            continue
        if len(cells) % 20 == 0:
            progress.done(seed / len(tris))
        members, src, dst = [seed], [px[seed]], [tris[seed]]
        poly = Polygon(px[seed])
        group[seed] = len(cells)
        frontier = [seed]
        while frontier:
            i = frontier.pop()
            for a in range(3):
                for j in edges[frozenset((key(tris[i][a]), key(tris[i][(a + 1) % 3])))]:
                    if group[j] >= 0 or flips[j] != flips[seed] or (parents and parents[j] != parents[seed]):
                        continue
                    S, D = np.vstack(src + [px[j]]), np.vstack(dst + [tris[j]])
                    M = _affine_from(S, D)
                    if np.abs(np.c_[S, np.ones(len(S))] @ M.T - D).max() > tol:
                        continue
                    u = unary_union([poly, Polygon(px[j])])
                    if u.geom_type != "Polygon" or u.interiors:
                        continue
                    poly = u.simplify(0)
                    members.append(j); src.append(px[j]); dst.append(tris[j])
                    group[j] = len(cells)
                    frontier.append(j)
        S, D = np.vstack(src), np.vstack(dst)
        ring = _with_corners(np.array(poly.exterior.coords[:-1]), corners)
        cells.append({"poly": np.round(ring, 5).tolist(), "affine": np.round(_affine_from(S, D), 7).tolist(),
                      "flip": bool(flips[seed]), "normal": np.round(_normals(tris[seed][None])[0], 5).tolist()})
        if parents:
            cells[-1]["parent"] = int(parents[seed])
    return cells


def _with_corners(ring: np.ndarray, corners: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """The ring with every triangle corner lying on its edges inserted.

    A neighbouring cell's corner on this cell's straight edge would otherwise
    be a T-junction: the two sides of the border get cut at different points.
    """
    lo, hi = ring.min(0) - 2 * eps, ring.max(0) + 2 * eps  # a corner on an edge lies in the ring's box
    corners = corners[((corners >= lo) & (corners <= hi)).all(1)]
    out = []
    for a, b in zip(ring, np.roll(ring, -1, 0)):
        out.append(a)
        ab = b - a
        L2 = ab @ ab
        t = (corners - a) @ ab / L2
        on = (t > eps) & (t < 1 - eps) & (np.abs((corners - a) @ np.array([-ab[1], ab[0]])) / np.sqrt(L2) < eps)
        for k in np.argsort(t[on]):
            q = corners[on][k]
            if not out or np.abs(q - out[-1]).max() > eps:
                out.append(q)
    return np.array(out)


SEARCH_GAIN = 0.05  # how much more of the print the searched alignment must cover to be kept


def fit(spec: PartSpec, root: str | None = None, tol: float = 1.2) -> dict:
    """Cut the part and map its printed triangles from the GeomDump decoration UVs.

    When the default alignment leaves much of a print off the part, the
    wider alignment search is tried as well and kept if it covers clearly more.
    """
    from .geomdump import aligned, part_mesh
    args = (spec.dump or design_number(spec.design), spec.part + ".dat", root)
    pose = {"tilt_x": spec.tilt_x, "mirror_x": spec.mirror_x, "turn": tuple(spec.turn)}
    # the bar's shares, by the seconds each step takes about; the search and its cut are mostly not
    # needed, so they only get the bar's last stretch (slow when they are, no jump when not)
    cut = 7.0 if spec.subdivide else 1.0
    first = np.cumsum([0.0, 0.0 if aligned(*args, **pose) else 0.5, cut])
    then = np.cumsum([0.0, 0.0 if aligned(*args, search=True, **pose) else 1.0, cut])
    at = np.r_[0.85 * first / first[-1], 0.85 + 0.15 * then[1:] / then[-1]]
    with progress.share(at[0], at[1], f"Lining the LEGO mesh up with {spec.part}.dat"):
        meshes = part_mesh(*args, **pose)
    with progress.share(at[1], at[2], f"Cutting the print into {spec.part}.dat"):
        entry = _fit_aligned(spec, *meshes, tol)
    cover = lambda e: min(f["coverage"] for f in e["faces"].values())
    if cover(entry) < 0.9:
        with progress.share(at[2], at[3], f"Trying other ways to line it up with {spec.part}.dat"):
            meshes = part_mesh(*args, search=True, **pose)
        with progress.share(at[3], at[4], f"Cutting the print into {spec.part}.dat"):
            other = _fit_aligned(spec, *meshes, tol)
        # A few points more is noise where the shapes differ (3960's dish curves unlike LEGO's):
        # nudging the print sideways for it pushed one side of the rim off the part.
        if cover(other) > cover(entry) + SEARCH_GAIN:
            entry = {**other, "search": True}  # which lining up it is (patternable.held_back makes it again)
    return entry


HOLLOW = 1.0  # LDU inside the part's hull before a face counts as inside it
AGREE = 0.6   # a triangle takes the print when LEGO's mesh there faces its way: the cosine between them, at least
# ... or, a hole in the print mended, this much when the triangles round it take the print (MEND_ROUND of
# those sharing a corner with it): where LDraw's mesh cuts across a crease that LEGO's follows (a wig's
# locks, 1987), the two face up to 70 degrees apart on the very same surface
MEND_AGREE = 0.3
LEVEL = 0.25  # LDU: two print objects as far from a triangle all over, to this, lie on each other there
LOST = 0.1   # a face losing this share of its triangles to one lying on it is fitted alone as well
MEND_ROUND = 0.6

# Places on an LDraw part that never take print, whatever LEGO's texture has there: upright
# cylinders ((x, z) of the axis, radius, LDU), a triangle wholly inside one staying plain.
# A minidoll torso's neck peg: LEGO's texture runs paint into its hole and onto its foot.
PROTECTED = {"1006030": (((0.0, 0.2), 4.05),)}


def protected(part: str, tri: np.ndarray) -> bool:
    """Whether the triangle lies on a place of the part that is kept plain (PROTECTED)."""
    return any((np.linalg.norm(tri[:, [0, 2]] - np.asarray(c), axis=1) <= r).all()
               for c, r in PROTECTED.get(part.lower(), ()))


def _hull_planes(tris) -> np.ndarray | None:
    """The convex hull's sides as rows (outward normal, offset), or None when it has none."""
    from scipy.spatial import ConvexHull
    pts = np.unique(np.round(np.asarray(tris).reshape(-1, 3), 3), axis=0)
    try:
        return ConvexHull(pts).equations
    except Exception:  # noqa: BLE001 - flat or too few points: no inside to speak of
        return None


def judging(spec: PartSpec, meshes: dict, tol: float = 1.2) -> tuple:
    """(deco, whole, hollow, judge) for a part and LEGO's mesh lined up with it. deco: {face: (triangles,
    UVs, normals)} of the mesh's print triangles; whole: the LDraw part's triangles; judge(tri, least):
    the print face an LDraw triangle takes when LEGO's mesh there faces its way (cosine at least
    `least`), or None; hollow fills with the triangles judge found turned into the part's hollow.
    Where two print objects lie on each other (24593's front, on the Shell another print is on), the
    one made for its print takes the triangle, not whichever is nearer by a hair (issue #85);
    judge.lost has, per face, the triangles it would have taken but for that."""
    from .geomdump import joined
    deco = {}
    plain_obj = {face: not obj.startswith("VME_") for face, obj in spec.faces}
    for face, obj in spec.faces:
        m = joined(meshes, obj)
        keep = np.linalg.norm(np.cross(m.tris[:, 1] - m.tris[:, 0], m.tris[:, 2] - m.tris[:, 0]), axis=1) > 1e-9
        # Some decoration objects are a whole copy of the part with UVs on the printed side only
        # (2449's Left): the rest, with no texture area, would take every LDraw triangle near it.
        mapped = keep & (uv_area(m.uvs) > 1e-9)
        if mapped.any():
            keep = mapped
        deco[face] = (m.tris[keep], m.uvs[keep], _normals(m.tris[keep]))

    from .ldraw_lib import flatten_part
    whole = flatten_part(spec.part + ".dat").tris
    hull, hollow = _hull_planes(whole), []  # hollow: still the part, for the coverage

    def judge(tri: np.ndarray, least: float):
        n = _normals(tri[None])[0]
        if not np.isfinite(n).all() or np.linalg.norm(n) < 0.5:
            return None
        if protected(spec.part, tri):
            return None
        c = tri.mean(0)
        if hull is not None:
            # A face turned into the part's own hollow takes no print (86500's inner shell, s\86500s02.dat,
            # which LEGO's mesh maps as well): well inside the hull and facing away from its nearest side.
            side = hull[:, :3] @ c + hull[:, 3]
            k = int(np.argmax(side))
            # facing it head-on (releases issue #48: a leg's or shoe's inner side, slanted to it, is printed)
            if side[k] < -HOLLOW and hull[k, :3] @ n < -0.9:
                hollow.append(tri)
                return None
        samples = np.vstack([c, tri, (tri + np.roll(tri, -1, 0)) / 2])
        found = []
        for i, (face, (dt, _, dn)) in enumerate(deco.items()):
            d, k = _closest(samples, dt)
            near = d < tol
            if not (near[0] or near.sum() >= 3):
                continue
            agree = dn[k[near]] @ n
            if np.median(agree) < least:  # the print faces the same way as this triangle
                continue
            found.append((float(d[near].mean()), plain_obj[face], i, face, d))
        if not found:
            return None
        best = min(found, key=lambda f: f[:3])
        level = [f for f in found if np.abs(f[4] - best[4]).max() < LEVEL]
        if len(level) > 1:
            best = min(level, key=lambda f: f[1:3])
            for f in level:
                if f is not best:
                    judge.lost.setdefault(f[3], set()).add(np.round(tri, 3).tobytes())
        return best[3]

    judge.lost = {}
    return deco, whole, hollow, judge


def _fit_aligned(spec: PartSpec, meshes: dict, residual: float, tol: float) -> dict:
    from .partcut import cut_part
    deco, whole, hollow, judge = judging(spec, meshes, tol)

    corner = lambda p: tuple(np.round(p, 3))
    at, strict = {}, {}  # the part's triangles by corner; and what each takes at AGREE
    for i, t in enumerate(whole):
        for p in t:
            at.setdefault(corner(p), []).append(i)

    def classify(tri: np.ndarray):
        face = judge(tri, AGREE)
        if face is not None:
            return face
        face = judge(tri, MEND_AGREE)
        if face is None:
            return None
        mine = {corner(p) for p in tri}
        round_it = {i for k in mine for i in at.get(k, ())}
        round_it = [i for i in round_it if not all(corner(p) in mine for p in whole[i])]
        for i in round_it:
            if i not in strict:
                strict[i] = judge(np.asarray(whole[i], float), AGREE)
        same = sum(strict[i] == face for i in round_it)
        return face if len(round_it) >= 3 and same >= MEND_ROUND * len(round_it) else None

    seen, total = [0], max(1, len(whole))

    def counted(tri: np.ndarray):
        seen[0] += 1
        if seen[0] % 50 == 0:
            progress.done(seen[0] / total)
        return classify(tri)

    cut_share = 0.1 if spec.subdivide else 0.5  # making and merging the fine cells takes the most by far
    with progress.share(0.0, cut_share):
        cut = cut_part(spec.part + ".dat", counted, faces=tuple(f for f, _ in spec.faces))
    faces = {}
    for i, (face, _) in enumerate(spec.faces):
        tris = cut.tris.get(face, [])
        dt, duv, dn = deco[face]
        extra = {}
        n = len(spec.faces)
        with progress.share(cut_share + (1 - cut_share) * i / n, cut_share + (1 - cut_share) * (i + 1) / n):
            if spec.subdivide:
                with progress.share(0.0, 0.4):
                    good, good_px, gpar, pfill = _fine_cells(tris, dt, duv, dn, spec.subdivide)
                with progress.share(0.4, 1.0):
                    cells, fill = _merge_cells(good, good_px, parents=gpar), []
                # Each LDraw triangle stays known, so ones left all plain collapse back (collapse_plain).
                extra = {"parents": [np.round(t, 4).tolist() for t in tris], "parent_fill": pfill,
                         **({"subs": cut.subs[face]} if cut.subs.get(face) else {})}
            else:
                good, good_px, fill = _vertex_cells(tris, dt, duv)
                cells = _merge_cells(good, good_px)
        # How much of the printed area lands on the LDraw surface (the library's part without
        # patternable surfaces counts: it is the part, only never printed on)
        cover = 0.0
        if tris:
            area = np.linalg.norm(np.cross(dt[:, 1] - dt[:, 0], dt[:, 2] - dt[:, 0]), axis=1) / 2
            d, _ = _closest(dt.mean(1), np.array(list(tris) + cut.structure + hollow))
            cover = float(area[d < tol].sum() / area.sum())
        faces[face] = {"obj": dict(spec.faces)[face], "cells": cells,
                       "plain": cut.plain.get(face, []), "fill": fill,
                       **({"with_print": cut.with_print[face]} if cut.with_print.get(face) else {}),
                       "triangles": len(tris), "coverage": round(cover, 3), **extra}
    alone = {}
    for face, obj in spec.faces if len(spec.faces) > 1 else ():
        n = len(judge.lost.get(face, ()))
        if n and n >= LOST * (n + faces[face]["triangles"]):  # its print alone still takes them all
            one = _fit_aligned(replace(spec, faces=((face, obj),)), meshes, residual, tol)
            alone[face] = {"common": one["common"], "faces": one["faces"]}
            faces[face]["coverage"] = max(faces[face]["coverage"], one["faces"][face]["coverage"])
    return {"design": spec.design, "kind": spec.kind, "title": spec.title, "residual": round(residual, 3),
            "common": cut.common, "faces": faces, **({"alone": alone} if alone else {}), **({"unpatternable": cut.kept} if cut.kept else {})}


def _one_colour(faces, surface, parents, printed, tol: float = 0.02) -> dict[int, int]:
    """{triangle: colour} for the printed LDraw triangles whose faces are all one colour and cover
    the triangle (to tol of its area), with no plain gap pieces of their own."""
    codes: dict[int, set] = {}
    area: dict[int, float] = {}
    for f in faces:
        c = surface.cells[f[2]]
        if c.parent not in printed:
            continue
        codes.setdefault(c.parent, set()).add(int(f[0]))
        q = c.points(np.asarray(f[1], float)[:, :2])
        area[c.parent] = area.get(c.parent, 0.0) + 0.5 * float(np.linalg.norm(
            sum(np.cross(q[k] - q[0], q[k + 1] - q[0]) for k in range(1, len(q) - 1))))
    out = {}
    fill = surface.extra.get("parent_fill") or {}
    for i, cs in codes.items():
        if len(cs) != 1 or not 0 <= i < len(parents) or fill.get(str(i)):
            continue
        t = np.array(parents[i], float)
        full = 0.5 * float(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])))
        if full > 1e-9 and abs(area[i] - full) <= tol * full:
            out[i] = next(iter(cs))
    return out


def _plain(t: np.ndarray, code: int = 16) -> str:
    return f"3 {int(code)} " + " ".join(f"{v:.4f}" for p in t[::-1] for v in p)


def _vertex_cells(tris, dt, duv):
    """Each corner takes the UV of the nearest decoration triangle: one texture position per corner."""
    verts = {tuple(np.round(p, 4)): p for t in tris for p in t}
    pts = np.array(list(verts.values())).reshape(-1, 3)
    uv_of = {}
    if len(pts):
        _, k = _closest(pts, dt)
        for (kk, p), i in zip(verts.items(), k):
            u, v = _uv_at(p, dt[i], duv[i])
            uv_of[kk] = (u * TEX, (1 - v) * TEX)
    good, good_px, fill = [], [], []
    for t in tris:
        q = np.array([uv_of[tuple(np.round(p, 4))] for p in t])
        if abs(_shoelace(q)) < 1e-6:  # folded flat in texture space: keep it plain
            fill.append(_plain(t))
            continue
        good.append(t); good_px.append(q)
    return good, good_px, fill


def _split(t: np.ndarray, size: float) -> list[np.ndarray]:
    """t cut into 4^k equal triangles (same plane) until every edge is at most `size`."""
    out = [t]
    while max(np.linalg.norm(x[(i + 1) % 3] - x[i]) for x in out for i in range(3)) > size and len(out) < 1024:
        nxt = []
        for a, b, c in out:
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            nxt += [np.array(x) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
        out = nxt
    return out


def _islands(uvs: np.ndarray) -> np.ndarray:
    """UV island of each decoration triangle (triangles sharing a UV corner are joined)."""
    parent = list(range(len(uvs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first: dict = {}
    for t, tri in enumerate(uvs):
        for q in tri:
            k = tuple(np.round(q, 5))
            if k in first:
                parent[root(t)] = root(first[k])
            else:
                first[k] = t
    return np.array([root(t) for t in range(len(uvs))])


def _ray_hits(pts: np.ndarray, n: np.ndarray, dt: np.ndarray, reach: float = 4.0) -> np.ndarray:
    """Index of the decoration triangle each point hits along +-n (nearest hit), or -1."""
    A, B, C = dt[:, 0], dt[:, 1], dt[:, 2]
    e1, e2 = B - A, C - A
    h = np.cross(n, e2)                      # (N, 3)
    a = (e1 * h).sum(1)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1 / np.where(ok, a, 1), 0)
    s = pts[:, None, :] - A[None]            # (m, N, 3)
    u = f * (s * h).sum(-1)
    q = np.cross(s, e1)
    v = f * (q @ n)
    t = f * (q * e2[None]).sum(-1)
    inside = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (np.abs(t) <= reach)
    t = np.where(inside, np.abs(t), np.inf)
    k = t.argmin(1)
    return np.where(np.isfinite(t[np.arange(len(pts)), k]), k, -1)


def _fine_cells(tris, dt, duv, dn, size):
    """Sub-triangles mapped by projecting onto the decoration mesh along the surface normal.

    For coarse LDraw meshes (arms) whose triangles span several of LEGO's UV
    islands. Each corner takes the UV where its normal ray hits a decoration
    triangle facing the same way. A sub-triangle whose corners land on
    different islands (at a seam) is mapped as a whole from the triangle its
    centre hits, extended across that triangle's plane. Sub-triangles that
    still come out stretched or mirrored are left plain.
    """
    island = _islands(duv)
    subs = []
    for i, t in enumerate(tris):
        if i % 20 == 0:
            progress.done(i / len(tris))
        n = _normals(t[None])[0]
        cand = np.nonzero(dn @ n > 0.3)[0]
        if not len(cand):
            cand = np.arange(len(dt))
        parts = _split(t, size)
        verts = {tuple(np.round(p, 4)): p for s in parts for p in s}
        pts = np.array(list(verts.values()))
        hit = _ray_hits(pts, n, dt[cand])
        miss = hit < 0
        if miss.any():
            hit[miss] = _closest(pts[miss], dt[cand])[1]
        vk = {kk: cand[i] for kk, i in zip(verts, hit)}
        cen = np.array([s.mean(0) for s in parts])
        ch = _ray_hits(cen, n, dt[cand])
        if (ch < 0).any():
            ch[ch < 0] = _closest(cen[ch < 0], dt[cand])[1]
        qs = []
        for s, c in zip(parts, cand[ch]):
            ks = [vk[tuple(np.round(p, 4))] for p in s]
            src = ks if all(island[k] == island[c] for k in ks) else [c, c, c]
            uv = np.array([_uv_at(p, dt[k], duv[k]) for p, k in zip(s, src)])
            if src is ks and len(set(ks)) > 1:  # one island cut through (releases issue #48: a heel's back seam)
                one = np.array([_uv_at(p, dt[c], duv[c]) for p in s])
                if _torn(s, uv, one):
                    uv = one
            qs.append(np.c_[uv[:, 0] * TEX, (1 - uv[:, 1]) * TEX])
        subs.append((parts, qs))
    def stretch(s, q):
        return max(np.linalg.norm(q[(i + 1) % 3] - q[i]) / (np.linalg.norm(s[(i + 1) % 3] - s[i]) + 1e-12) for i in range(3))
    dens = [stretch(s, q) for parts, qs in subs for s, q in zip(parts, qs)]
    med = float(np.median(dens)) if dens else 1.0
    good, good_px, gpar, pfill = [], [], [], {}  # pfill: plain sub-triangles per LDraw triangle
    wholes, signs_of = {}, {}
    for pi, (parts, qs) in enumerate(subs):
        signs = [np.sign(_shoelace(q)) for q in qs]
        major = 1 if sum(signs) >= 0 else -1
        signs_of[pi] = (signs, major)
        kept = [(s, q) for s, q, sg in zip(parts, qs, signs) if sg == major and stretch(s, q) <= 3 * med]
        whole = _whole(tris[pi], parts, qs) if len(kept) == len(parts) > 1 else None
        if whole is not None:
            wholes[pi] = whole
    # A cut-up triangle beside a whole one takes the whole one's straight map along their shared edge:
    # sampled on their own its points there could miss it by up to WHOLE_PX, and a print edge crossing
    # it would be cut at two points a little apart (a T-junction between the two)
    line = {}
    for pi, q in wholes.items():
        t = tris[pi]
        for a in range(3):
            b = (a + 1) % 3
            line[frozenset((tuple(np.round(t[a], 4)), tuple(np.round(t[b], 4))))] = (t[a], t[b], q[a], q[b])
    for pi, (parts, qs) in enumerate(subs):
        if pi in wholes or not line:
            continue
        t = tris[pi]
        for a in range(3):
            e = line.get(frozenset((tuple(np.round(t[a], 4)), tuple(np.round(t[(a + 1) % 3], 4)))))
            if e is None:
                continue
            A, B, qa, qb = e
            d = B - A
            L2 = d @ d
            for s, q in zip(parts, qs):
                for k, p in enumerate(s):
                    u = (p - A) @ d / L2
                    if -1e-9 <= u <= 1 + 1e-9 and np.linalg.norm(A + u * d - p) < 1e-6:
                        to = qa + u * (qb - qa)
                        # the same texture island only: across a UV seam the point stays put (releases issue #48)
                        if np.abs(q[k] - to).max() <= WHOLE_PX:
                            q[k] = to
    for pi, (parts, qs) in enumerate(subs):
        signs, major = signs_of[pi]
        if pi in wholes:  # the texture lies on it as one flat image: no need to cut it up
            good.append(tris[pi]); good_px.append(wholes[pi]); gpar.append(pi)
            continue
        for s, q, sg in zip(parts, qs, signs):
            if sg != major or stretch(s, q) > 3 * med:
                pfill.setdefault(str(pi), []).append(_plain(s))
            else:
                good.append(s); good_px.append(q); gpar.append(pi)
    return good, good_px, gpar, pfill


TORN = 2.0  # how much more stretched than its centre's own map a piece's corner map may be


def _torn(s: np.ndarray, uv: np.ndarray, one: np.ndarray) -> bool:
    """Corner UVs tearing the piece s across a cut in one texture island: turned over against, or far
    more stretched than, the map of the triangle its centre hits (releases issue #48: where a shoe's
    texture strip wraps round the heel and meets itself)."""
    def st(q):
        return max(np.linalg.norm(q[(i + 1) % 3] - q[i]) / (np.linalg.norm(s[(i + 1) % 3] - s[i]) + 1e-12)
                   for i in range(3))
    return _shoelace(uv) * _shoelace(one) < 0 or st(uv) > TORN * st(one)


WHOLE_PX = 0.5  # how far (texture px of TEX) a sub-triangle corner may be from one map of the whole triangle


def _whole(t: np.ndarray, parts: list, qs: list) -> np.ndarray | None:
    """The texture position of t's corners when one affine map of t fits every one of its sub-triangles'
    corners to within WHOLE_PX (releases #39: a flat or gently curved print was cut into 3 LDU cells
    for nothing, and their corners on the triangle's edges were T-junctions beside plain subparts).

    The corners keep the positions they were sampled at, so a neighbour sharing an edge maps it alike.
    None when the print bends across t, as over one of LEGO's UV seams: then the cells are needed."""
    at = {}
    for s, q in zip(parts, qs):
        for p, uv in zip(s, q):
            at.setdefault(tuple(np.round(p, 4)), []).append(uv)
    try:
        corner = np.array([at[tuple(np.round(p, 4))][0] for p in t])
    except KeyError:
        return None
    if abs(_shoelace(corner)) < 1e-6:
        return None
    # barycentric weights of each sub corner in t, then the miss of the map through t's corners
    e1, e2 = t[1] - t[0], t[2] - t[0]
    G = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
    pts = np.array([np.fromiter(k, float) for k in at])
    rhs = np.c_[(pts - t[0]) @ e1, (pts - t[0]) @ e2]
    w = np.linalg.solve(G, rhs.T).T
    want = corner[0] + w[:, :1] * (corner[1] - corner[0]) + w[:, 1:] * (corner[2] - corner[0])
    for (k, uvs), m in zip(at.items(), want):
        if max(np.abs(np.array(uvs) - m).max(1)) > WHOLE_PX:
            return None
    return corner
