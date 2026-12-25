"""Part surfaces a texture can be laid onto.

A surface is a set of flat cells. Each cell is a polygon in texture pixel
space plus an affine map from texture pixels to LDraw coordinates. Region
polygons are cut along the cell borders before triangulation, so every face
lies entirely on one flat facet of the part, and two cells sharing a border
map the shared points to the same place.

How texture pixels relate to the part ("projection"):
  lego      LEGO's own decoration mapping, fitted once from the GeomDump UVs
            (bench/fit_lego_projection.py) and stored below. Heads are an
            unrolled cylinder (texture x follows the angle around the head),
            torsos an affine map onto the flat front. Every head texture uses
            design 3626 and every torso 3814, so one mapping per side covers
            all of them. This is the default.
  classic   the earlier calibrated guesses: straight-on projection for heads,
            bounding-box mapping for torsos.
  geomdump  refit from the GeomDump OBJ at run time (to check the stored
            numbers, or for parts without stored ones).

The maps keep the image the right way round when seen from outside, so
faces with positive shoelace area in image space are clockwise seen from
outside (ldraw_out.part_text writes them reversed, BFC CERTIFY CCW).
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union


@dataclass
class Cell:
    poly: np.ndarray       # (n, 2) texture px, any winding
    affine: np.ndarray     # (3, 3): [X, Y, Z] = affine @ [px, py, 1]
    flip: bool = False     # the map mirrors the image: write faces in reverse order
    parent: int = -1       # subdivided surfaces: the LDraw triangle this cell lies on
    pieces: list | None = None  # merged flat cells (merge_flat): [(poly, affine)], mapped piecewise
    patch: int = -1        # a shared base's patch the cell lies on (bases.py), -1 off the base

    def map(self, pts: np.ndarray) -> np.ndarray:
        xyz = self.points(pts)
        return xyz[::-1] if self.flip else xyz

    def points(self, pts: np.ndarray) -> np.ndarray:
        """LDraw position of each texture px point, in the given order (map() reverses the
        order of a flipped cell's, as it maps faces)."""
        pts = np.asarray(pts, float)
        if not self.pieces:
            xyz = np.c_[pts, np.ones(len(pts))] @ self.affine.T
        else:
            # Each point takes the map of the piece it lies in (the first one, on a shared
            # border, where the two agree), so a point maps the same in every face.
            xyz = np.c_[pts, np.ones(len(pts))] @ self.affine.T
            todo = np.ones(len(pts), bool)
            for g, (_, A) in zip(self._piece_areas, self.pieces):
                hit = todo & shapely.contains_xy(g, pts[:, 0], pts[:, 1])
                xyz[hit] = np.c_[pts[hit], np.ones(int(hit.sum()))] @ A.T
                todo &= ~hit
            for i in np.flatnonzero(todo):  # just outside every piece: the nearest one's map
                d = [Polygon(poly).distance(Point(pts[i])) for poly, _ in self.pieces]
                xyz[i] = np.r_[pts[i], 1.0] @ self.pieces[int(np.argmin(d))][1].T
        return xyz

    @cached_property
    def _piece_areas(self) -> list[Polygon]:
        # what points() tests each point against; a cell is never changed once made
        return [Polygon(poly).buffer(1e-6) for poly, _ in self.pieces]

    def fingerprint(self, h) -> None:
        """Feed everything that tells this cell apart into the hash h."""
        for a in (self.poly, self.affine, *(x for q, A in self.pieces or () for x in (q, A))):
            a = np.ascontiguousarray(a, float)
            h.update(repr(a.shape).encode()); h.update(a.tobytes())
        h.update(repr((self.flip, self.parent, self.patch, len(self.pieces or ()))).encode())

    def transformed(self, f, T: np.ndarray) -> "Cell":
        """The cell with its texture px moved by f and the maps composed with T (px' -> px)."""
        pieces = [(f(q), A @ T) for q, A in self.pieces] if self.pieces else None
        return Cell(f(self.poly), self.affine @ T, self.flip, self.parent, pieces, self.patch)


def merge_flat(cells: list[Cell], plane_tol: float = 1e-3, edge_tol: float = 1e-3,
               map_tol: float = 0.02, by_parent: bool = False, parent_tol: float = 0.2) -> list[Cell]:
    """Neighbouring cells on one plane whose maps agree, merged into one cell each.

    A flat face fitted from LEGO's UVs (the 1x1 round tile is a fan of
    triangles from its centre) comes out as several cells whose affine maps
    differ only by UV noise. Cutting every region along their borders gave
    fans of thin triangles and vertices nobody placed. A merged cell keeps
    its parts' maps (Cell.pieces), so every point lands where it did before;
    only the cuts go. Cells merge when they share an edge, lie on one plane
    (within plane_tol LDU, the .dat precision: LEGO meshes bend flat faces by
    about that), agree on the shared edge (edge_tol LDU), have
    the same flip and their linear maps differ by under map_tol. Subdivided
    surfaces (cells with a parent) are left as they are, unless by_parent:
    then the cells of one LDraw triangle (same parent and patch) merge while
    every two of a group have linear maps within parent_tol of each other and
    none overlap in texture px. They lie on that triangle, and their maps
    differ on purpose (LEGO's surface bends under the flat LDraw triangle),
    so the pieces keep them and every face corner lands as before; regions
    are cut along the LDraw triangles and real UV seams only, not into a
    3 LDU grid. A face edge crossing from one piece to another is straight
    where the map bends a little (under 0.06 LDU on 11575's prints, half a
    texture px); across a seam the map changes too much for that (a convex
    face could fold), so seams stay cuts.
    """
    n = len(cells)
    if n < 2:
        return cells
    h = hashlib.blake2b(digest_size=20)
    h.update(repr((plane_tol, edge_tol, map_tol, by_parent, parent_tol)).encode())
    for c in cells:
        c.fingerprint(h)
    key = h.digest()
    with _merged_lock:
        if key in _merged:
            _merged.move_to_end(key)
            return list(_merged[key])
    out = _merge_flat(cells, plane_tol, edge_tol, map_tol, by_parent, parent_tol)
    with _merged_lock:
        _merged[key] = out
        while len(_merged) > 32:
            _merged.popitem(last=False)
    return list(out)


# merge_flat's results by what went in: every convert of a curved part asks again for the
# same part at the same size, and merging takes seconds on the subdivided ones (arms).
_merged: OrderedDict = OrderedDict()
_merged_lock = threading.Lock()


def _merge_flat(cells, plane_tol, edge_tol, map_tol, by_parent, parent_tol) -> list[Cell]:
    n = len(cells)
    polys = [Polygon(c.poly).buffer(0) for c in cells]
    planes = []
    for c in cells:
        nrm = np.cross(c.affine[:, 0], c.affine[:, 1])
        nrm = nrm / (np.linalg.norm(nrm) or 1.0)
        planes.append((nrm, float(nrm @ c.affine[:, 2])))

    def corners(c):
        return np.c_[c.poly, np.ones(len(c.poly))] @ c.affine.T

    up = list(range(n))
    whole: dict[int, Polygon] = {}  # by_parent: each group's cells together, and which they are
    members: dict[int, list[int]] = {}

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    tree = shapely.STRtree(polys)
    for a, b in zip(*tree.query(polys, predicate="intersects")):
        a, b = int(a), int(b)
        if a >= b or find(a) == find(b):
            continue
        ca, cb = cells[a], cells[b]
        if ca.flip != cb.flip:
            continue
        same = by_parent and ca.parent >= 0 and ca.parent == cb.parent and ca.patch == cb.patch
        if not same and (ca.parent >= 0 or cb.parent >= 0):  # subdivided (arms): pieces mapped on purpose
            continue
        shared = polys[a].boundary.intersection(polys[b].boundary)
        if shared.length <= 1e-6:
            continue
        sp = np.array([q for g in getattr(shared, "geoms", [shared]) for q in g.coords])
        h = np.c_[sp, np.ones(len(sp))]
        if same:
            # Next to a UV seam the pieces can overlap in texture px (each is mapped from the
            # decoration triangle under its centre): there a point would have two places.
            ra, rb = find(a), find(b)
            ga, gb = whole.get(ra, polys[ra]), whole.get(rb, polys[rb])
            ma, mb = members.get(ra, [ra]), members.get(rb, [rb])
            close = all(np.linalg.norm(cells[i].affine[:, :2] - cells[j].affine[:, :2])
                        <= parent_tol * np.linalg.norm(cells[i].affine[:, :2]) for i in ma for j in mb)
            if close and np.abs(h @ ca.affine.T - h @ cb.affine.T).max() <= edge_tol \
                    and ga.intersection(gb).area <= 1e-6 * min(ga.area, gb.area):
                up[rb] = ra
                whole[ra] = unary_union([ga, gb])
                members[ra] = ma + mb
            continue
        (na, da), (nb, db) = planes[a], planes[b]
        if abs(na @ nb) < 1 - 1e-6 or np.abs(corners(cb) @ na - da).max() > plane_tol \
                or np.abs(corners(ca) @ nb - db).max() > plane_tol:
            continue
        La, Lb = ca.affine[:, :2], cb.affine[:, :2]
        if np.linalg.norm(La - Lb) > map_tol * np.linalg.norm(La):
            continue
        if np.abs(h @ ca.affine.T - h @ cb.affine.T).max() > edge_tol:
            continue
        # A ring of flat cells round a hole (a stud's rim) merged whole would have a hole too and
        # be split back into every cell, cuts and all; it stops one merge short instead.
        ra, rb = find(a), find(b)
        u = unary_union([whole.get(ra, polys[ra]), whole.get(rb, polys[rb])])
        if u.geom_type != "Polygon" or u.interiors:
            continue
        up[rb] = ra
        whole[ra] = u
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in sorted(groups.values()):
        if len(members) == 1:
            out.append(cells[members[0]])
            continue
        u = unary_union([polys[i] for i in members])
        if u.geom_type != "Polygon" or u.interiors:
            out += [cells[i] for i in members]
            continue
        src = np.vstack([cells[i].poly for i in members])
        dst = np.vstack([corners(cells[i]) for i in members])
        first = cells[members[0]]
        out.append(Cell(np.array(u.exterior.coords[:-1]), _affine_from(src, dst), first.flip, first.parent,
                        [p for i in members for p in (cells[i].pieces or [(cells[i].poly, cells[i].affine)])],
                        first.patch))
    return out


def whole_parents(cells: list[Cell], parents, edge_tol: float = 0.05) -> list[Cell]:
    """The cells of each of the given LDraw triangles (Cell.parent) joined into one cell where
    they lie together in texture px: lines that follow the mesh follow the part's own triangles,
    not the pieces a triangle is mapped in (merge_flat keeps pieces apart whose maps differ too
    much for a face to cross them; a triangle taken whole has no face crossing anything). Cells
    join when they share an edge, agree along it on the part (edge_tol LDU), mirror alike, lie
    on the same patch and don't overlap; a triangle whose texture is in several places (a seam
    through it) stays that many cells. The joined cell keeps its pieces' maps."""
    parents = set(int(p) for p in parents)
    idx = [i for i, c in enumerate(cells) if c.parent in parents]
    if len(idx) < 2:
        return cells
    polys = {i: Polygon(cells[i].poly).buffer(0) for i in idx}
    up = {i: i for i in idx}
    whole = dict(polys)

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    by: dict[int, list[int]] = {}
    for i in idx:
        by.setdefault(cells[i].parent, []).append(i)
    for group in by.values():
        again = len(group) > 1
        while again:  # until no two of the triangle's groups join any more
            again = False
            for a in group:
                for b in group:
                    ra, rb = find(a), find(b)
                    if ra == rb:
                        continue
                    ca, cb = cells[a], cells[b]
                    if ca.flip != cb.flip or ca.patch != cb.patch:
                        continue
                    shared = polys[a].boundary.intersection(polys[b].boundary)
                    if shared.length <= 1e-6:
                        continue
                    sp = np.array([q for g in getattr(shared, "geoms", [shared]) for q in g.coords])
                    if np.abs(ca.points(sp) - cb.points(sp)).max() > edge_tol:
                        continue
                    ga, gb = whole[ra], whole[rb]
                    if ga.intersection(gb).area > 1e-6 * min(ga.area, gb.area):
                        continue
                    u = unary_union([ga, gb])
                    if u.geom_type != "Polygon" or u.interiors:
                        continue
                    up[rb] = ra
                    whole[ra] = u
                    again = True
    groups: dict[int, list[int]] = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)
    if all(len(m) == 1 for m in groups.values()):
        return cells
    out, gone = list(cells), set()
    for root, members in groups.items():
        if len(members) == 1:
            continue
        src = np.vstack([cells[i].poly for i in members])
        dst = np.vstack([cells[i].points(cells[i].poly) for i in members])
        first = cells[members[0]]
        out[members[0]] = Cell(np.array(whole[root].exterior.coords[:-1]), _affine_from(src, dst), first.flip,
                               first.parent, [p for i in members for p in (cells[i].pieces or [(cells[i].poly, cells[i].affine)])],
                               first.patch)
        gone.update(members[1:])
    return [c for i, c in enumerate(out) if i not in gone]


@dataclass
class Surface:
    name: str
    cells: list[Cell]
    tex_size: tuple[int, int]                       # texture px the cells refer to
    base_lines: list[str] = field(default_factory=list)
    mapping: str = "default"                        # how texture px were tied to the part
    extra: dict = field(default_factory=dict)       # subdivided surfaces: parent triangles (lego_parts)

    def _with(self, cells, size) -> "Surface":
        return Surface(self.name, cells, size, self.base_lines, self.mapping, self.extra)

    def scaled(self, w: int, h: int) -> "Surface":
        """Same surface for a texture of a different pixel size."""
        sx, sy = self.tex_size[0] / w, self.tex_size[1] / h
        S = np.diag([sx, sy, 1.0])
        return self._with([c.transformed(lambda q: q / [sx, sy], S) for c in self.cells], (w, h))

    def merged(self) -> "Surface":
        """Same surface with neighbouring cells on one plane merged (merge_flat); a subdivided
        surface's cells merged per LDraw triangle."""
        cells = merge_flat(self.cells, by_parent=self.subdivided)
        return self if len(cells) == len(self.cells) else self._with(cells, self.tex_size)

    def areas(self) -> list[Polygon]:
        """Each cell's outline as a valid shapely polygon (what regions are cut along)."""
        return list(_by_outlines(self.cells, "areas", lambda: [Polygon(c.poly).buffer(0) for c in self.cells]))

    def domain(self):
        """All of the surface's cells together: the area it prints on."""
        return _by_outlines(self.cells, "domain", lambda: unary_union(self.areas()))

    @property
    def subdivided(self) -> bool:
        return bool(self.extra.get("parents"))

    def flat_maps(self) -> list | None:
        """Per cell, for a subdivided surface's merged cells (mapped piecewise): texture px ->
        2D coordinates in the plane of its LDraw triangle, else None. Such a cell's edges are
        straight there but bend a little in px, so mesh.triangulate triangulates it there:
        three points along an LDraw edge would make a face with no area (or one folded over)."""
        if not self.subdivided:
            return None
        out = []
        for c in self.cells:
            if not c.pieces:
                out.append(None)
                continue
            A = c.pieces[0][1]
            e1 = A[:, 0] / np.linalg.norm(A[:, 0])
            e2 = np.cross(np.cross(A[:, 0], A[:, 1]), e1)
            e2 /= np.linalg.norm(e2)  # px x, y -> e1, e2 keeps the px winding
            out.append(_PlaneMap(c, A[:, 2], np.stack([e1, e2], 1)))
        return out if any(f is not None for f in out) else None

    def bounds(self) -> tuple[float, float, float, float]:
        p = np.vstack([c.poly for c in self.cells])
        return p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()

    def padding(self) -> tuple[int, int, int, int]:
        """Whole pixels to add (left, top, right, bottom) so every cell lies on the texture."""
        x0, y0, x1, y1 = self.bounds()
        w, h = self.tex_size
        return (int(np.ceil(max(0, -x0))), int(np.ceil(max(0, -y0))),
                int(np.ceil(max(0, x1 - w))), int(np.ceil(max(0, y1 - h))))

    def shifted(self, dx: float, dy: float, size: tuple[int, int]) -> "Surface":
        """Same surface on a texture padded by (dx, dy) at the top-left, now `size` px."""
        T = np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1.0]])
        return self._with([c.transformed(lambda q: q + [dx, dy], T) for c in self.cells], size)


class _PlaneMap:
    """Texture px -> 2D coordinates in the plane of a cell's LDraw triangle (Surface.flat_maps).
    key tells the map apart from every other (mesh.triangulate keeps faces by it)."""

    def __init__(self, cell: Cell, o: np.ndarray, B: np.ndarray):
        self.cell, self.o, self.B = cell, o, B
        h = hashlib.blake2b(digest_size=20)
        cell.fingerprint(h)
        h.update(o.tobytes()); h.update(B.tobytes())
        self.key = h.digest()

    def __call__(self, q) -> np.ndarray:
        return (self.cell.points(q) - self.o) @ self.B


# Surface.areas and Surface.domain by the cells' outlines: the same part is asked for them
# on every convert, and a subdivided one has thousands of cells.
_outlines: OrderedDict = OrderedDict()


def _by_outlines(cells: list[Cell], what: str, make):
    h = hashlib.blake2b(digest_size=20)
    for c in cells:
        a = np.ascontiguousarray(c.poly, float)
        h.update(repr(a.shape).encode()); h.update(a.tobytes())
    key = (what, h.digest())
    with _merged_lock:
        if key in _outlines:
            _outlines.move_to_end(key)
            return _outlines[key]
    got = make()
    with _merged_lock:
        _outlines[key] = got
        while len(_outlines) > 64:
            _outlines.popitem(last=False)
    return got


def _affine_from(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares affine map taking 2D points src to 3D points dst (exact for planar cells)."""
    A = np.c_[src, np.ones(len(src))]
    M, *_ = np.linalg.lstsq(A, dst, rcond=None)
    return M.T


def _cells_for(px: np.ndarray, p3: np.ndarray) -> list[Cell]:
    """One cell for a (planar) facet; when no single affine map fits its corners it is mapped
    piecewise, by its two triangles, so its faces are not cut along the diagonal."""
    M = _affine_from(px, p3)
    if np.abs(np.c_[px, np.ones(len(px))] @ M.T - p3).max() < 1e-6:
        return [Cell(px, M)]
    return [Cell(px, M, pieces=[(px[t], _affine_from(px[t], p3[t])) for t in ([0, 1, 2], [0, 2, 3])])]


# --- minifig torso (973) -------------------------------------------------------
# The front is a flat face at z=-10 whose outline narrows at the neck.
TORSO_OUTLINE = [(-12, 0), (12, 0), (14.345, 2), (19, 29), (19, 32), (-19, 32), (-19, 29), (-14.345, 2)]


def _flip(line: str) -> str:
    """Reverse a type 3/4 line's winding (973.dat is CCW-certified, our files are CW)."""
    t = line.split()
    pts = [t[i:i + 3] for i in range(2, len(t), 3)]
    return " ".join(t[:2] + [v for p in reversed(pts) for v in p])


TORSO_PLAIN_CCW = {
    "front": ["4 16 -19 32 -10 19 32 -10 19 29 -10 -19 29 -10",
              "4 16 14.345 2 -10 -14.345 2 -10 -19 29 -10 19 29 -10",
              "4 16 12 0 -10 -12 0 -10 -14.345 2 -10 14.345 2 -10"],
    "back": ["4 16 -19 29 10 19 29 10 19 32 10 -19 32 10",
             "4 16 19 29 10 -19 29 10 -14.345 2 10 14.345 2 10",
             "4 16 14.345 2 10 -14.345 2 10 -12 0 10 12 0 10"],
}
TORSO_PLAIN = {k: [_flip(x) for x in v] for k, v in TORSO_PLAIN_CCW.items()}
TORSO_BASE = [r"1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\973s01.dat",
              "1 16 0 -4 0 4.243 0 -4.243 0 -8 0 -4.243 0 -4.243 1-4cyli.dat"]


def torso_box_mapping(side: str, size: int = 512) -> np.ndarray:
    """Default (2, 3) map from LDraw (x, y) to texture px: the square covers x -19..19, y 0..32."""
    k = size / 38.0
    sign = 1 if side == "front" else -1  # back: image left is +X
    return np.array([[sign * k, 0, 19 * k], [0, size / 32.0, 0]])


def torso(side: str = "front", size: int = 512, mapping: np.ndarray | None = None, label: str = "default") -> Surface:
    M = torso_box_mapping(side, size) if mapping is None else mapping
    z = -10.0 if side == "front" else 10.0
    pts3 = np.array([(x, y, z) for x, y in TORSO_OUTLINE])
    px = np.c_[pts3[:, :2], np.ones(len(pts3))] @ M.T
    return Surface(f"torso-{side}", [Cell(px, _affine_from(px, pts3))], (size, size), TORSO_BASE, label)


# --- minifig head (3626c) --------------------------------------------------------
HEAD_R = 13.0
HEAD_Y0, HEAD_Y1 = 4.0, 17.0
SEGMENTS = 16  # the base part's primitives are 16-segment


@dataclass
class HeadMapping:
    """512 px head texture to head: py = cv + sv * Y, and px = cu + su * X ("planar",
    straight-on projection) or px = cu + su * 13 * angle ("arc", unrolled cylinder).

    The planar defaults were calibrated against the 161 official 3626cp
    patterns (bench.head_fit). LEGO's own UVs are arc-length, which keeps the
    texture's scale around the sides; fit_head_mapping derives those.
    """
    cu: float = 256.0
    su: float = 13.6
    cv: float = 70.0
    sv: float = 18.0
    model: str = "planar"

    def to_px(self, x: np.ndarray, y: np.ndarray, angle: np.ndarray, r: np.ndarray) -> np.ndarray:
        u = self.su * (HEAD_R * angle if self.model == "arc" else r * np.sin(angle))
        return np.c_[self.cu + u, self.cv + self.sv * y]


def _head_rings() -> list[tuple[float, float]]:
    """(radius, y) rings from the top rim through the cylinder to the bottom rim.

    The rims are t04o6250 tori: tube centre at r=8, tube radii 5 (r) and 4 (y),
    sampled every 22.5 degrees of tube angle like the primitive.
    """
    phi = np.radians(np.arange(0, 91, 22.5))
    top = [(8 + 5 * np.cos(p), HEAD_Y0 - 4 * np.sin(p)) for p in phi[::-1]]
    bot = [(8 + 5 * np.cos(p), HEAD_Y1 + 4 * np.sin(p)) for p in phi]
    return top + bot


# The plain halves of the head's outer face (cylinder and both rims), as the library writes them
HEAD_FRONT_FACE = ["1 16 0 4 0 13 0 0 0 13 0 0 0 -13 2-4cyli.dat",
                   "1 16 0 4 0 0 0 -8 0 -6.4 0 -8 0 0 t04o6250.dat",
                   "1 16 0 4 0 8 0 0 0 -6.4 0 0 0 -8 t04o6250.dat",
                   "1 16 0 17 0 0 0 8 0 6.4 0 -8 0 0 t04o6250.dat",
                   "1 16 0 17 0 -8 0 0 0 6.4 0 0 0 -8 t04o6250.dat"]
HALF_BACK_FACE = r"1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\3626bs04.dat"  # ~Minifig Head - Half Back Face


def _sub(name: str) -> str:
    return f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\{name}.dat"


# The head types, which differ only in their stud (releases #34): {type: (its subpart without the
# outer face, or None; the subpart a print on the front only goes on, with the back of the head)}.
# No 3626a has a print on its back, and its only subpart has the back of the head.
HEAD_TYPES = {
    "3626a": (None, [_sub("3626as01")]),
    "3626b": (_sub("3626bs02"), [_sub("3626bs02"), HALF_BACK_FACE]),
    "3626c": (_sub("3626cs02"), [_sub("3626cs01")]),
    "28621": (_sub("28621s01"), [_sub("28621s01"), HALF_BACK_FACE]),
}
HEAD_TYPE_TITLES = {"3626a": "Minifig Head with Solid Stud", "3626b": "Minifig Head with Blocked Hollow Stud",
                    "3626c": "Minifig Head with Hollow Stud", "28621": "Minifig Head with Vented Stud"}


def head_base(sides: set[str], head_type: str | None = None) -> list[str]:
    """The head's lines besides its printed sides: the type's subpart and the plain halves."""
    faceless, front_only = HEAD_TYPES[head_type if head_type in HEAD_TYPES else "3626c"]
    if "back" not in sides:
        return list(front_only)
    if faceless is None:
        raise ValueError(f"{head_type} has no print on its back in LDraw (its subpart has the back of the head): "
                         "pick another head type")
    return [faceless] + ([] if "front" in sides else HEAD_FRONT_FACE)


# The conditional lines of the plain head's front half, which is all the library's subpart has. The
# head's other lines come with its subparts and its plain halves.
HEAD_FRONT_LINES = _sub("3626bs05")


@lru_cache(maxsize=1)
def _head_front_lines() -> np.ndarray:
    from . import ldraw_lib
    try:
        return ldraw_lib.flatten_text(HEAD_FRONT_LINES).cond
    except OSError:  # no library
        return np.zeros((0, 4, 3))


def head_lines(sides: set[str], lines: list[str], half: list[str] = (), digits: int | None = None) -> list[str]:
    """The plain head's conditional lines under the printed sides, whole as the plain head has
    them and whatever the print's shapes are, without those that lines (the rest of the head:
    its subparts and the primitives of plain areas) have already. half: the lines of a subpart
    the head draws twice, the second time mirrored."""
    from . import ldraw_lib
    from .ldraw_out import _fmt, resolve_digits
    front = _head_front_lines()
    if not len(front):
        _head_front_lines.cache_clear()  # a library may be set up later
        return []
    want = [front * s for s, side in (((1, 1, 1), "front"), ((-1, 1, -1), "back")) if side in sides]
    if not want:
        return []
    have, twice = (ldraw_lib.flatten_text("\n".join(l for l in ls if l[:2] in ("1 ", "5 "))).cond for ls in (lines, half))
    have = np.concatenate([have, twice, twice * (-1, 1, 1)])
    digits, out = resolve_digits(digits), []
    for line in np.concatenate(want):
        turned = [line[list(p)] for p in ((0, 1, 2, 3), (1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2))]
        if len(have) and min(np.abs(have - t).max((1, 2)).min() for t in turned) < 0.02:
            continue
        have = np.concatenate([have, line[None]])  # both sides have the lines where they meet
        out.append("5 24 " + " ".join(_fmt(v, digits) for v in line.ravel()))
    return ["0 // Conditional lines of the plain head"] + out if out else []


HEAD_BASE = {"front": head_base({"front"}), "back": head_base({"back"}), "both": head_base({"front", "back"})}


def _head_point(side: str, r, y, a) -> np.ndarray:
    """Head surface point for angle a (radians, -90..90 deg from the viewer's left to right)."""
    if side == "front":  # faces -Z; seen from the front, +X is to the viewer's right
        return np.stack([r * np.sin(a), y, -r * np.cos(a)], -1)
    return np.stack([-r * np.sin(a), y, r * np.cos(a)], -1)  # back: viewer's right is -X


def head(side: str = "front", m: HeadMapping | None = None, size: int = 512, label: str = "default") -> Surface:
    m = m or HeadMapping()
    s = size / 512.0
    angles = np.linspace(-np.pi / 2, np.pi / 2, SEGMENTS // 2 + 1)
    rings = _head_rings()
    cells = []
    for (r0, y0), (r1, y1) in zip(rings[:-1], rings[1:]):
        for a0, a1 in zip(angles[:-1], angles[1:]):
            r = np.array([r0, r0, r1, r1]); y = np.array([y0, y0, y1, y1]); a = np.array([a0, a1, a1, a0])
            p3 = _head_point(side, r, y, a)
            px = m.to_px(p3[:, 0], y, a, r) * s
            cells += _cells_for(px, p3)
    return Surface(f"head-{side}", cells, (size, size), HEAD_BASE[side], label)


# Classic projection surfaces (also the geometry reference for the other projections).
SURFACES = {
    "torso-front": lambda: torso("front", label="classic projection"),
    "torso-back": lambda: torso("back", label="classic projection"),
    "head-front": lambda: head("front", label="classic projection"),
    "head-back": lambda: head("back", label="classic projection"),
}

# LEGO design ID -> LDraw part and which texture faces map to which surface
CURVED_PARTS = {
    "11003814": ("973", {"Front": "torso-front", "Back": "torso-back"}),
    "11003626": ("3626c", {"Front": "head-front", "Back": "head-back"}),
}
# Their surfaces are made by hand here: a fit of the same design (autoparts) must never replace them,
# or the page's "torso-front" stops naming anything and saving fails.
HAND_MADE = frozenset(CURVED_PARTS)
PART_TITLES = {"973": "Minifig Torso", "3626c": "Minifig Head"}

# Parts mapped straight from LEGO's decoration UVs (lego_parts.py): hips, legs, round tile, ...
from . import lego_parts  # noqa: E402

for _s in lego_parts.SPECS:
    CURVED_PARTS[_s.design] = (_s.part, {f: f"{_s.kind}-{f.lower()}" for f, _ in _s.faces})
    PART_TITLES[_s.part] = _s.title
    for _f, _ in _s.faces:
        SURFACES[f"{_s.kind}-{_f.lower()}"] = (lambda k=_s.kind, f=_f: lego_parts.surface(k, f))


def part_for_surface(name: str) -> str:
    p = next((p for p, faces in CURVED_PARTS.values() if name in faces.values()), None)
    if p is None:
        raise ValueError(f"no part has the surface {name!r}: open the part again (it may need fitting)")
    return p


def base_lines(part: str, sides: set[str], colors: dict[str, int] | None = None,
               head_type: str | None = None) -> list[str]:
    """colors: a multi-colour mould's regions (lego_parts.base_lines). head_type: a head's type
    (HEAD_TYPES: 3626a, 3626b, 3626c or 28621), 3626c when not given."""
    if part in lego_parts.BY_PART:
        return lego_parts.base_lines(part, sides, colors=colors)
    if part == "973":
        out = list(TORSO_BASE)
        for side in ("front", "back"):
            if side not in sides:
                out += TORSO_PLAIN[side]
        return out
    if part == "3626c":
        return head_base(sides, head_type)
    return []


# --- mappings fitted to LEGO's decoration UVs (GeomDump) ----------------------------
def fit_head_mapping(mesh, side: str, size: int = 512) -> tuple[HeadMapping, float]:
    """Arc-length head mapping from a decoration mesh, and its RMS residual in px."""
    p = mesh.tris.reshape(-1, 3)
    uv = mesh.uvs.reshape(-1, 2)
    a = np.arctan2(p[:, 0], -p[:, 2]) if side == "front" else np.arctan2(-p[:, 0], p[:, 2])
    pu, pv = uv[:, 0] * size, (1 - uv[:, 1]) * size
    (cu, k), *_ = np.linalg.lstsq(np.c_[np.ones(len(a)), HEAD_R * a], pu, rcond=None)
    (cv, sv), *_ = np.linalg.lstsq(np.c_[np.ones(len(a)), p[:, 1]], pv, rcond=None)
    res = np.sqrt(np.mean((cu + k * HEAD_R * a - pu) ** 2 + (cv + sv * p[:, 1] - pv) ** 2))
    s = 512.0 / size
    return HeadMapping(cu * s, k * s, cv * s, sv * s, "arc"), float(res)


def fit_torso_mapping(mesh, side: str, size: int = 512) -> tuple[np.ndarray, float]:
    """Affine LDraw (x, y) -> texture px for a torso face, and its RMS residual in px.

    The real torso front is a little smaller than LDraw's (30 LDU tall against
    32), so the decoration mesh is first stretched onto the LDraw face's
    extent: the print fills the LDraw face as it fills the real one.
    """
    p = mesh.tris.reshape(-1, 2 + 1)[:, :2]
    uv = mesh.uvs.reshape(-1, 2)
    xs, ys = np.array(TORSO_OUTLINE)[:, 0], np.array(TORSO_OUTLINE)[:, 1]
    lo, hi = p.min(0), p.max(0)
    q = np.c_[xs.min() + (p[:, 0] - lo[0]) / (hi[0] - lo[0]) * (xs.max() - xs.min()),
              ys.min() + (p[:, 1] - lo[1]) / (hi[1] - lo[1]) * (ys.max() - ys.min())]
    target = np.c_[uv[:, 0] * size, (1 - uv[:, 1]) * size]
    A = np.c_[q, np.ones(len(q))]
    M, *_ = np.linalg.lstsq(A, target, rcond=None)
    res = np.sqrt(np.mean(((A @ M) - target) ** 2) * 2)
    return M.T, float(res)


def texture_object(texture_name: str) -> tuple[str, str] | None:
    """('3626', 'VME_11003626_2DP_Front_1') from '1000023_0_VME_11003626_2DP_Front_1.png'."""
    m = re.match(r"^\d+_\d+_(VME_1100(\d+)_.+)\.png$", texture_name, re.I)
    return (m.group(2), m.group(1)) if m else None


@lru_cache(maxsize=256)
def _fitted(name: str, design: str, obj: str, root: str) -> tuple[object, float] | None:
    from .geomdump import obj_path, part_mesh
    if obj_path(design, root) is None:
        return None
    part = next((p for d, (p, _) in CURVED_PARTS.items() if d == "1100" + design), None)
    if part is None:
        return None
    meshes, _ = part_mesh(design, part + ".dat", root)
    if obj not in meshes:
        return None
    kind, side = name.split("-")
    return (fit_head_mapping if kind == "head" else fit_torso_mapping)(meshes[obj], side)


# LEGO projection, fitted from GeomDump 3626.obj / 3814.obj (residual about 2 px of 512).
LEGO_HEAD = HeadMapping(cu=256.0, su=12.42, cv=58.66, sv=18.65, model="arc")
LEGO_TORSO = {
    "front": np.array([[13.5674, -0.0075, 256.231], [-0.0004, 15.9225, -0.1508]]),
    "back": np.array([[-13.5555, 0.0491, 255.5134], [0.0538, 15.8783, 1.3524]]),
}
PROJECTIONS = ("lego", "classic", "geomdump")


def surface_for(name: str, texture_path: str | None = None, *, projection: str = "lego",
                geomdump: str | None = None, together: bool = False) -> Surface:
    """The surface for a texture under the chosen projection (see the module doc). together: the
    part's other prints are on it too, so where two lie on each other only one takes the triangles
    (lego_parts.judging)."""
    kind, side = name.split("-")
    if kind in lego_parts.BY_KIND:
        return _lego_part_surface(kind, side, projection, together)
    if projection == "geomdump" and texture_path:
        from . import config
        ref = texture_object(os.path.basename(texture_path))
        root = geomdump or config.geomdump_dir()
        fit = _fitted(name, ref[0], ref[1], root) if ref and root else None
        if fit is not None:
            mapping, res = fit
            label = f"Original geom UVs ({ref[1]}, fit residual {res:.1f} px)"
            return head(side, mapping, label=label) if kind == "head" else torso(side, mapping=mapping, label=label)
        projection = "lego"  # no dump for this texture
    if projection == "lego":
        label = "Original projection"
        return head(side, LEGO_HEAD, label=label) if kind == "head" else torso(side, mapping=LEGO_TORSO[side], label=label)
    return SURFACES[name]()


@lru_cache(maxsize=32)
def _refit(kind: str, root: str) -> dict:
    spec = lego_parts.BY_KIND[kind]
    return {spec.part: lego_parts.fit(replace(spec, part=lego_parts.real_part(spec.part)), root)}


def _lego_part_surface(kind: str, side: str, projection: str, together: bool = False) -> Surface:
    """Parts without a hand-made surface only have LEGO's mapping; geomdump refits it live."""
    spec = lego_parts.BY_KIND[kind]
    face = next(f for f, _ in spec.faces if f.lower() == side)
    if projection == "geomdump":
        from . import config
        from .geomdump import obj_path
        root = config.geomdump_dir()
        if obj_path(spec.dump or lego_parts.design_number(spec.design), root):
            return lego_parts.surface(kind, face, _refit(kind, root), f"Original geom UVs (refit, {spec.design})",
                                      together=together)
    return lego_parts.surface(kind, face, together=together)
