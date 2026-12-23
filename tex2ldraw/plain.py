"""Plain areas of a printed surface: the cells no print touches.

Their traced faces are left out where a library primitive draws the same: on a
head, a run of plain 22.5 degree segments of the cylinder band is written as
1-4/1-8/1-16cyli and of a rim as t04/t08/t16o6250 tori, the way the library's
head patterns write what is not printed. They are only mirrored or turned by
90 degrees (releases #35), so a piece starts on a quarter of the head or ends
on one (a 1-16 piece) or on its half (a 1-8 piece); a plain segment no piece
fits keeps its faces, as the library's patterns keep quads there. Elsewhere a plain cell keeps its own
face, the cell itself: one quad (a head's cells are its facets). A flat face (a
torso side, a tile) is one cell, so a symmetric part cuts it along a box round
the print first (framed, box_cells): the margins become plain cells, in the part.
"""
from __future__ import annotations

from math import cos, radians, sin

import numpy as np

from .surfaces import HEAD_R, HEAD_Y0, HEAD_Y1

SEG = 22.5  # degrees: the head's 16 segments, as its primitives have them
CYLI = ((4, "1-4cyli.dat"), (2, "1-8cyli.dat"), (1, "1-16cyli.dat"))  # segments each covers
TORI = ((4, "t04o6250.dat"), (2, "t08o6250.dat"), (1, "t16o6250.dat"))


def plain_cells(faces, main_color: int | None = None) -> set[int]:
    """Cells that have faces and only plain ones (part colour, or main_color)."""
    plain = {16} | ({main_color} if main_color is not None else set())
    seen, printed = set(), set()
    for f in faces:
        if len(f) > 2:
            seen.add(f[2])
            if int(f[0]) not in plain:
                printed.add(f[2])
    return seen - printed


def _num(v: float) -> str:
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _line(y0: float, r: float, ry: float, phi: float, name: str, mirror: bool = False) -> str:
    """A primitive at height y0, its local angle 0 turned to phi degrees about y, scaled r (x, z) and ry (y);
    mirror first swaps x and z (its angles a go to 90 - a)."""
    c, s = round(cos(radians(phi))), round(sin(radians(phi)))  # only quarter turns
    m = [-r * s, 0, r * c, 0, ry, 0, r * c, 0, r * s] if mirror else [r * c, 0, -r * s, 0, ry, 0, r * s, 0, r * c]
    return "1 16 0 " + _num(y0) + " 0 " + " ".join(_num(v) for v in m) + " " + name


def _tile(segs: set[int], pieces) -> list[tuple[int, int, str]]:
    """(first segment, segments, name) of the primitives that draw the plain segments, each only
    mirrored or turned by quarters: a piece of n segments covers 0..n of a quarter, or (mirrored)
    4-n..4. Segments no piece fits are left out."""
    out, j = [], 0
    while j < 16:
        for n, name in pieces:
            o = j % 4
            if (o == 0 or o + n == 4) and o + n <= 4 and all((j + k) in segs for k in range(n)):
                out.append((j, n, name))
                j += n
                break
        else:
            j += 1
    return out


def _placed(y0: float, r: float, ry: float, first: int, n: int, name: str) -> str:
    q, o = divmod(first, 4)
    return _line(y0, r, ry, q * 90, name, mirror=o != 0)


def head_prims(surface, cells: set[int]) -> tuple[set[int], list[str]]:
    """(the cells drawn by primitives, the primitive lines) for plain cells of a head surface."""
    if surface is None or not surface.name.startswith("head-") or not cells:
        return set(), []
    from .surfaces import _head_rings
    rings = _head_rings()
    ring_rows = {(round(min(a[1], b[1]), 3), round(max(a[1], b[1]), 3)) for a, b in zip(rings[:-1], rings[1:])}
    # the band by its rows (cut_rows may have cut it), each rim as a whole: a rim that was cut
    # is no torus any more
    groups: dict[tuple, list[int]] = {}
    cut_rims = set()
    for i, c in enumerate(surface.cells):
        q = c.map(np.asarray(c.poly, float))
        p = q.mean(0)
        row = (round(float(q[:, 1].min()), 3), round(float(q[:, 1].max()), 3))
        seg = int(np.floor((np.degrees(np.arctan2(p[2], p[0])) % 360) / SEG))
        if p[1] < HEAD_Y0 - 1e-6 or p[1] > HEAD_Y1 + 1e-6:
            rim = "top" if p[1] < HEAD_Y0 else "bottom"
            if row not in ring_rows:
                cut_rims.add(rim)
            groups.setdefault((rim, seg), []).append(i)
        else:
            groups.setdefault(("band", row, seg), []).append(i)
    covered, lines = set(), []
    for key in sorted({k[:-1] for k in groups}):
        if key[0] in cut_rims:
            continue
        segs = {k[-1] for k, members in groups.items() if k[:-1] == key and all(m in cells for m in members)}
        if key[0] == "band":
            (ya, yb) = key[1]
            placed = [(_placed(ya, HEAD_R, yb - ya, j, n, name), j, n) for j, n, name in _tile(segs, CYLI)]
        else:  # the rims: tube centre at r = 8, radii 5 (r) and 4 (y), as in the base part
            y0, ry = (HEAD_Y0, -6.4) if key[0] == "top" else (HEAD_Y1, 6.4)
            placed = [(_placed(y0, 8, ry, j, n, name), j, n) for j, n, name in _tile(segs, TORI)]
        for line, first, n in placed:
            lines.append(line)
            for s in range(first, first + n):
                covered.update(groups[key + (s,)])
    return covered, lines


PAD = 2  # working px of plain kept round the print inside its box
MIN_MARGIN = 3  # working px: a thinner margin round the box is left in the box


def print_box(codes: np.ndarray, axis: int | None = None) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) working px round every printed (not part colour) pixel, PAD px out and
    centred on axis when given; None when there is no print or no margin worth a cell."""
    H, W = codes.shape
    ys, xs = np.nonzero(codes != 16)
    if not len(xs):
        return None
    x0, x1 = int(xs.min()) - PAD, int(xs.max()) + 1 + PAD
    if axis is not None:
        d = max(axis - x0, x1 - axis)
        x0, x1 = axis - d, axis + d
    x0, y0 = max(x0, 0), max(int(ys.min()) - PAD, 0)
    x1, y1 = min(x1, W), min(int(ys.max()) + 1 + PAD, H)
    x0, y0 = (0 if x0 < MIN_MARGIN else x0), (0 if y0 < MIN_MARGIN else y0)
    x1, y1 = (W if W - x1 < MIN_MARGIN else x1), (H if H - y1 < MIN_MARGIN else y1)
    return None if (x0, y0, x1, y1) == (0, 0, W, H) else (x0, y0, x1, y1)


def _bands(box) -> list:
    """The box and the four bands round it (above, below, left, right), as shapely boxes."""
    from shapely.geometry import box as rect
    x0, y0, x1, y1 = box
    big = 1e6
    return [rect(x0, y0, x1, y1), rect(-big, -big, big, y0), rect(-big, y1, big, big),
            rect(-big, y0, x0, y1), rect(x1, y0, big, y1)]


def _pieces(g, box) -> list[np.ndarray]:
    out = []
    for b in _bands(box):
        piece = g.intersection(b)
        for p in getattr(piece, "geoms", [piece]):
            if p.geom_type == "Polygon" and p.area > 1e-6:
                out.append(np.array(p.exterior.coords[:-1]))
    return out


def framed(surface, box):
    """The surface with each cell cut into the part inside the print box and the margins round it:
    the margins hold no print, so they are written as plain cells (one quad each on a flat face)."""
    from shapely.geometry import Polygon
    from .surfaces import Cell
    cells = [Cell(p, c.affine, c.flip, c.parent, c.pieces, c.patch)
             for c in surface.cells for p in _pieces(Polygon(c.poly).buffer(0), box)]
    return surface._with(cells, surface.tex_size)


def box_cells(W: int, H: int, box) -> list:
    """Cells for a flat tile (no surface): the print box and the margins of the W x H image."""
    from shapely.geometry import Polygon, box as rect
    return [Polygon(p) for p in _pieces(rect(0, 0, W, H), box)]


MAX_CUTS = 6
NEAR = 0.01  # of the height: a cut this near a cell's own border goes on it (0.3 LDU on a head), not beside it


def level_edges(polys) -> list[float]:
    """The heights of the cells' horizontal edges."""
    out = set()
    for p in polys:
        p = np.asarray(p, float)
        q = np.roll(p, -1, 0)
        out |= set(p[(np.abs(p[:, 1] - q[:, 1]) < 1e-6) & (np.abs(p[:, 0] - q[:, 0]) > 1e-6), 1].tolist())
    return sorted(out)


def kept_rows(mask: np.ndarray, edges=()) -> list[float]:
    """Heights (working px) to cut the cells at, just above and below the rows holding what must
    stay as printed (mask), so the rest of a tall cell (a head's cylinder band) can be mirrored.
    Close runs of rows are taken together, for at most MAX_CUTS cuts. edges: the heights of the
    cells' own borders (level_edges): a cut beside one would leave a strip a hair high all along
    it, so it goes on the border where that is clear of what is kept (issue #76)."""
    H = mask.shape[0]
    near = NEAR * H
    rows = np.nonzero(mask.any(1))[0]
    if not len(rows):
        return []
    runs = []
    for r in rows:
        if runs and r <= runs[-1][1] + 2 * PAD + near:
            runs[-1][1] = r + 1
        else:
            runs.append([int(r), int(r) + 1])
    while 2 * len(runs) > MAX_CUTS:
        k = int(np.argmin([b[0] - a[1] for a, b in zip(runs[:-1], runs[1:])]))
        runs[k:k + 2] = [[runs[k][0], runs[k + 1][1]]]
    edges = [0.0, float(H), *edges]

    def snapped(y, lo, hi):
        there = [e for e in edges if lo <= e <= hi]
        return min(there, key=lambda e: abs(e - y)) if there else float(y)
    cuts = {snapped(r0 - PAD, r0 - PAD - near, r0) for r0, _ in runs} \
        | {snapped(r1 + PAD, r1, r1 + PAD + near) for _, r1 in runs}
    return sorted(c for c in cuts if 0 < c < H)


def _cut(poly: np.ndarray, ys: list[float]) -> list[np.ndarray]:
    """A convex or concave cell polygon cut along the horizontal lines ys that cross it."""
    from shapely.geometry import Polygon, box as rect
    g = Polygon(poly).buffer(0)
    y0, y1 = g.bounds[1], g.bounds[3]
    inner = [y for y in ys if y0 + 1e-6 < y < y1 - 1e-6]
    if not inner:
        return [np.asarray(poly, float)]
    out = []
    for a, b in zip([y0] + inner, inner + [y1]):
        piece = g.intersection(rect(-1e6, a, 1e6, b))
        for p in getattr(piece, "geoms", [piece]):
            if p.geom_type == "Polygon" and p.area > 1e-6:
                out.append(np.array(p.exterior.coords[:-1]))
    return out


def cut_rows(surface, ys: list[float]):
    """The surface with every cell cut along the rows ys (each cut runs through every cell it
    crosses, so the pieces meet without T-junctions)."""
    from .surfaces import Cell
    if not ys:
        return surface
    cells = [Cell(p, c.affine, c.flip, c.parent, c.pieces, c.patch) for c in surface.cells for p in _cut(c.poly, ys)]
    return surface._with(cells, surface.tex_size)


def cut_polys(polys: list, ys: list[float]) -> list:
    from shapely.geometry import Polygon
    return [Polygon(p) for g in polys for p in _cut(np.asarray(g.exterior.coords[:-1]), ys)]


def collapse(faces, surface, main_color: int | None = None, cells: set[int] | None = None) -> tuple[list, list[str]]:
    """(faces to write, primitive lines in place of the others). cells: the plain cells, when known
    (a symmetric part's, see symmetry.plain_kinds); else every cell with only plain faces."""
    cells = plain_cells(faces, main_color) if cells is None else cells
    covered, lines = head_prims(surface, cells)
    if not covered:
        return faces, []
    return [f for f in faces if len(f) < 3 or f[2] not in covered], lines
