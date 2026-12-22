"""Mirror-symmetric patterns: one half in a subpart, drawn twice (docs/symmetry-plan.md).

The library writes many symmetric prints as a subpart holding the half at x >= 0,
referenced once as it is and once mirrored (`-1 0 0 0 1 0 0 0 1`). This module
does that for heads, torsos and flat tiles, mirrored about LDraw x = 0:

  detect      how well the quantised image matches its own mirror image
  symmetrize  the master half copied over the other side wherever the two
              sides agree; regions that have no counterpart (text, logos) and
              their mirror images form the asymmetric zone, kept as printed
  mesh        regions labelled per zone (master half, mirror half, asymmetric),
              so every region on the master side ends at the axis; chains split
              at each other's mirrored junctions, the master side simplified and
              the other side mirrored from it, so the two halves match exactly
  output      master-half faces go into the subpart, their mirror images are
              left to the mirrored reference, asymmetric faces go into the part

Everything is in working pixels until the faces are mapped. The surface is made
symmetric too (master-side cells mirrored over), so a mirrored face maps to the
exact mirror image of its master face, and the axis maps to x = 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box

from .boundary import OUTSIDE, Chain, trace_chains
from .regions import label_regions

MASTER, MIRROR, ASYM, ASYM_M = 0, 1, 2, 3  # ASYM_M: the asymmetric zone on the mirror side
MIRROR_X = "-1 0 0 0 1 0 0 0 1"
SUPPORTED = ("head-front", "head-back", "torso-front", "torso-back")


@dataclass
class Symmetry:
    """How a side was made symmetric (pipeline.Result.symmetry)."""
    axis: int                    # working px: the mirror line x = axis on the pixel-corner lattice
    master_right: bool           # the master half (LDraw x >= 0) is the image's right side
    match: float                 # share of printed pixels that match the mirror image, before forcing
    best_axis: float             # where the match is best, working px (off-centre prints)
    best_match: float
    asym_share: float = 0.0      # share of the image kept as printed (asymmetric zone)
    forced: float = 0.0          # share of the printed pixels rewritten on the mirror side
    # share of the printed pixels that match their mirror image but stay as printed: they hold
    # or cross a kept area's mirror place, and mirroring them would mirror its outline
    adapted: float = 0.0
    # per face: "sub" (the half), "mirror" (its copy), "parent" (kept as printed), "adapt" (in the
    # part around what is kept, fitted to the mirrored halves) or "plain" (in a cell no print touches:
    # in the part, as primitives where they fit)
    kinds: list[str] = field(default_factory=list)
    unmatched: int = 0           # mirror-side chains with no master counterpart (should be 0)
    fixes: list = field(default_factory=list)  # the hand-chosen region modes that took effect (symmetrize)

    def note(self) -> str | None:
        """What could not be mirrored, for the user, or None."""
        if self.adapted < 0.01:  # below that it is blend pixels along kept areas
            return None
        if "sub" not in self.kinds:
            return ("Nothing could be mirrored without mirroring the areas kept as printed: "
                    "the part is written as usual.")
        return (f"{self.adapted:.1%} of the print could not be mirrored: it holds or crosses "
                "the mirror place of an area kept as printed, so it stays as printed.")

    def summary(self) -> dict:
        n = {k: self.kinds.count(k) for k in ("sub", "mirror", "parent", "adapt", "plain")}
        return {"axis": self.axis, "master": "right" if self.master_right else "left",
                "match": round(self.match, 4), "best_axis": round(self.best_axis, 2),
                "best_match": round(self.best_match, 4), "asym_share": round(self.asym_share, 4),
                "forced": round(self.forced, 4), "adapted": round(self.adapted, 4),
                "unmatched": self.unmatched, "note": self.note(), **n}


# --- mirror helpers -----------------------------------------------------------------
def mirror_src(W: int, a: int) -> tuple[np.ndarray, np.ndarray]:
    """For each column x, its mirror column about the lattice line x = a, and whether it is in the image."""
    src = 2 * a - 1 - np.arange(W)
    return src, (src >= 0) & (src < W)


def mirror_cols(arr: np.ndarray, a: int, fill) -> np.ndarray:
    src, ok = mirror_src(arr.shape[1], a)
    out = np.full_like(arr, fill)
    out[:, ok] = arr[:, src[ok]]
    return out


def mirror_pts(pts: np.ndarray, a: float) -> np.ndarray:
    p = np.array(pts, float, copy=True)
    p[:, 0] = 2 * a - p[:, 0]
    return p


# --- detection ------------------------------------------------------------------------
def _match(codes: np.ndarray, a: int, is_plain: np.ndarray) -> float:
    """is_plain: codes in the plain colours (the same for every axis tried, so found once)."""
    m = mirror_cols(codes, a, -10 ** 6)
    _, ok = mirror_src(codes.shape[1], a)
    printed = ~is_plain | ~mirror_cols(is_plain, a, True)  # outside the image: masked by ok
    printed &= ok[None, :]
    n = int(printed.sum())
    return float((codes == m)[printed].sum() / n) if n else 1.0


def detect(codes: np.ndarray, a: int, plain: set[int] | None = None, search: int | None = None) -> tuple[float, float, float]:
    """(match at a, best axis, its match): the share of printed pixels whose mirror pixel has their colour.

    The axis is also tried a few pixels to either side (search, default 2 % of the
    width), to tell a print that is not symmetric from one printed off-centre.
    """
    plain = {16} if plain is None else plain
    W = codes.shape[1]
    k = max(2, W // 50) if search is None else search
    is_plain = np.isin(codes, list(plain))
    here = _match(codes, a, is_plain)
    best = (here, float(a))
    for d in range(-k, k + 1):
        if d and 0 < a + d < W:
            m = _match(codes, a + d, is_plain)
            if m > best[0] + 1e-9:
                best = (m, float(a + d))
    return here, best[1], best[0]


# --- forcing ----------------------------------------------------------------------------
def asymmetric_mask(codes: np.ndarray, a: int, tol: float, min_score: float,
                    labels: np.ndarray | None = None) -> np.ndarray:
    """Pixels of the regions that have no counterpart in the mirror image.

    A region's score is the share of its pixels with a pixel of the same colour
    in the mirror image within tol px; a highlight printed a little off its
    mirror place scores high (it gets forced), a letter scores low (it stays).
    """
    from scipy import ndimage  # 0.4 s to import: not at the UI's start
    labels = label_regions(codes) if labels is None else labels
    m = mirror_cols(codes, a, -10 ** 6)
    hit = np.zeros(codes.shape, bool)
    for c in np.unique(codes):
        own = codes == c
        near = ndimage.distance_transform_edt(m != c) <= tol
        hit[own] = near[own]
    area = np.bincount(labels.ravel())
    score = np.bincount(labels.ravel(), hit.ravel().astype(float)) / np.maximum(area, 1)
    return score[labels] < min_score


KEEP, FORCE = "keep", "force"  # a region's mode chosen by hand: as printed, in the part / made symmetric


def symmetrize(codes: np.ndarray, a: int, master_right: bool, *, tol: float = 2.0,
               min_score: float = 0.8, fixes=()) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float, str]], np.ndarray]:
    """(forced codes, zone per pixel: MASTER, MIRROR, or ASYM / ASYM_M on the master / mirror side,
    the fixes that took effect, the pixels kept as printed for their own sake: the rest of
    the asymmetric zone is there so nothing of them is mirrored).

    The asymmetric zone is the regions without a counterpart plus their mirror
    images (so it is symmetric itself), and every column whose mirror lies
    outside the image. Elsewhere the mirror side takes the master side's colours.
    The zone then takes in, whole, every region its border would cut (_grow).
    fixes: (x, y, KEEP or FORCE) in working px, chosen by hand: the region at that
    point is kept as printed, or made symmetric with its mirror place, whatever
    the score says. One per region, the last one for a region wins.
    """
    H, W = codes.shape
    src, ok = mirror_src(W, a)
    labels = label_regions(codes)
    A = asymmetric_mask(codes, a, tol, min_score, labels)
    by_region: dict[int, tuple[float, float, str]] = {}
    for x, y, mode in fixes:
        if mode in (KEEP, FORCE) and 0 <= x < W and 0 <= y < H:
            r = int(labels[int(y), int(x)])
            by_region.pop(r, None)
            by_region[r] = (float(x), float(y), mode)
    forced = np.zeros(codes.shape, bool)
    chosen = np.zeros(int(labels.max()) + 1, bool)
    for r, (_, _, mode) in by_region.items():
        chosen[r] = True
        m = labels == r
        if mode == KEEP:
            A |= m
        else:
            A &= ~m
            forced |= m
    A |= ~ok[None, :]
    cols = np.arange(W)
    master = (cols >= a) if master_right else (cols < a)

    def apply(A, forced):
        Z = A | mirror_cols(A, a, True)
        Z &= ~(forced | mirror_cols(forced, a, False))
        Z |= ~ok[None, :]
        out = codes.copy()
        take = ~Z & ~master[None, :]
        out[take] = codes[:, np.where(ok, src, 0)][take]
        return Z, out
    Z, out = apply(A, forced)
    noise = _noise(labels, A & ok[None, :] & ~chosen[labels], out, Z, a)
    if noise.any():
        A &= ~noise
        forced |= noise
        Z, out = apply(A, forced)
    Z = _grow(out, Z, a, ok)
    zone = np.where(master[None, :], np.where(Z, ASYM, MASTER), np.where(Z, ASYM_M, MIRROR)).astype(np.int8)
    return out, zone, list(by_region.values()), A


NOISE = 0.05  # a kept area this small next to the printed area its mirror place would take from the halves is made symmetric


def _noise(labels: np.ndarray, auto: np.ndarray, out: np.ndarray, Z: np.ndarray, a: int) -> np.ndarray:
    """The pixels of the regions kept by score (auto) that are too small to be worth what they cost:
    a sliver along an eye's edge whose mirror place cuts into the other eye would take both eyes
    out of the halves (_grow). Plain regions cost nothing; a region chosen by hand is never here."""
    n = int(labels.max()) + 1
    lab = label_regions(out)
    m = lab.max() + 1
    printed = np.bincount(lab.ravel(), (out != 16).ravel().astype(float), minlength=m)
    whole = np.bincount(lab.ravel(), Z.ravel().astype(float), minlength=m) >= np.bincount(lab.ravel(), minlength=m)
    there = mirror_cols(np.where(auto, labels, -1), a, -1)  # each kept region at its mirror place
    hit = there >= 0
    key = np.unique(there[hit].astype(np.int64) * m + lab[hit])  # (kept region, region there) as one number
    pairs = np.stack([key // m, key % m], 1)
    pairs = pairs[~whole[pairs[:, 1]]]
    cost = np.bincount(pairs[:, 0], printed[pairs[:, 1]], minlength=n)
    area = np.bincount(labels[auto], minlength=n)
    drop = (area > 0) & (area < NOISE * cost)
    return drop[labels] & auto


def _grow(out: np.ndarray, Z: np.ndarray, a: int, ok: np.ndarray) -> np.ndarray:
    """Z with every region of out that it cuts through added, and its mirror image, until it cuts none.

    A kept area's mirror place lies inside some other region (the background around an
    eyebrow); left in the halves, that region would carry the kept area's outline mirrored.
    Taken whole into the part instead, it stays as printed around the kept area and meets
    the mirrored regions along their own borders. Columns without a mirror are left out:
    their straight cut mirrors nothing."""
    lab = label_regions(out)[:, ok]
    n = int(lab.max()) + 1 if lab.size else 1
    area = np.bincount(lab.ravel(), minlength=n)
    Z = Z.copy()
    while True:
        inside = np.bincount(lab.ravel(), Z[:, ok].ravel(), minlength=n)
        cut = (inside > 0) & (inside < area)
        if not cut.any():
            return Z
        Z[:, ok] |= cut[lab]
        Z |= mirror_cols(Z, a, False)


def _fix_pinches(key: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """regions.fix_diagonals for the zone-keyed image: a 2x2 block whose diagonal pixels share a key
    and whose other two pixels do not gets one of those filled from the diagonal. A pixel only takes
    a key from its own zone (the symmetric zones' mirror blocks get the mirrored fix in the same
    pass), so the regions stay symmetric."""
    k = key.copy()
    for _ in range(64):
        a, b = k[:-1, :-1], k[:-1, 1:]
        d, e = k[1:, :-1], k[1:, 1:]
        main = (a == e) & (b != a) & (d != a)
        anti = (b == d) & (a != b) & (e != b) & ~main
        changed = False
        # (block mask, the pixel to fill, the pixel it copies), as offsets in the block
        for m, (ty, tx), (fy, fx) in ((main, (0, 1), (0, 0)), (main, (1, 0), (0, 0)),
                                      (anti, (0, 0), (0, 1)), (anti, (1, 1), (0, 1))):
            ys, xs = np.nonzero(m)
            for y, x in zip(ys, xs):
                if not m[y, x]:
                    continue
                if zone[y + ty, x + tx] == zone[y + fy, x + fx] and k[y + ty, x + tx] != k[y + fy, x + fx]:
                    k[y + ty, x + tx] = k[y + fy, x + fx]
                    m[y, x] = False
                    changed = True
        if not changed:
            return k
    return k


# --- chains ------------------------------------------------------------------------------
def _split(chains: list[Chain], cut: set[tuple[float, float]], touch) -> list[Chain]:
    """Chains that touch() split at every interior point in cut (closed loops become open)."""
    out = []
    for c in chains:
        pts = c.points
        if not touch(c):
            out.append(c)
            continue
        if c.closed:
            loop = pts[:-1]
            idx = [i for i in range(len(loop)) if (loop[i, 0], loop[i, 1]) in cut]
            if not idx:
                out.append(c)
                continue
            loop = np.roll(loop, -idx[0], axis=0)
            pts = np.vstack([loop, loop[:1]])
            idx = [i - idx[0] for i in idx[1:]]
        else:
            idx = [i for i in range(1, len(pts) - 1) if (pts[i, 0], pts[i, 1]) in cut]
        bounds = [0] + idx + [len(pts) - 1]
        for s, e in zip(bounds[:-1], bounds[1:]):
            out.append(Chain(pts[s:e + 1].copy(), c.left, c.right, False))
    return out


def _key(pts: np.ndarray) -> tuple:
    return (len(pts), frozenset(map(tuple, np.asarray(pts, float).tolist())))


def _area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


@dataclass
class Layout:
    labels: np.ndarray
    region_codes: np.ndarray
    region_zone: np.ndarray
    chains: list[Chain]
    pairs: dict[int, int]     # master chain -> its mirror-side counterpart
    unmatched: int


def layout(codes: np.ndarray, zone: np.ndarray, a: int) -> Layout:
    """Regions per zone (so every region lies on one side of the axis), their chains split at
    mirrored junctions, and which chain mirrors which."""
    key = _fix_pinches(codes.astype(np.int64) * 4 + zone, zone)
    labels = label_regions(key)
    n = int(labels.max()) + 1
    flat_key = np.zeros(n, np.int64)
    flat_key[labels.ravel()] = key.ravel()
    region_codes = (flat_key // 4).astype(np.int32)
    region_zone = (flat_key % 4).astype(np.int8)
    chains = trace_chains(labels)

    def zones(c):
        return {int(region_zone[r]) for r in (c.left, c.right) if r != OUTSIDE}
    junctions = {(float(p[0]), float(p[1])) for c in chains if not c.closed for p in (c.points[0], c.points[-1])}
    cut = {(2 * a - x, y) for x, y in junctions}
    chains = _split(chains, cut, lambda c: bool(zones(c) & {MASTER, MIRROR}))
    mirror_side = {}
    for j, c in enumerate(chains):
        z = zones(c)
        if MIRROR in z and MASTER not in z:
            mirror_side[_key(c.points)] = j
    pairs, unmatched = {}, 0
    for i, c in enumerate(chains):
        z = zones(c)
        if MASTER in z and MIRROR not in z:
            j = mirror_side.pop(_key(mirror_pts(c.points, a)), None)
            if j is None:
                unmatched += 1
            else:
                pairs[i] = j
    return Layout(labels, region_codes, region_zone, chains, pairs, unmatched + len(mirror_side))


def mirrored_chain(master_raw: np.ndarray, master_simp: np.ndarray, other_raw: np.ndarray, a: float) -> np.ndarray:
    """The master chain's simplified points mirrored onto its counterpart, in the counterpart's direction."""
    m = mirror_pts(master_simp, a)
    raw = mirror_pts(master_raw, a)
    if len(raw) and np.array_equal(raw[0], other_raw[0]) and np.array_equal(raw[-1], other_raw[-1]) \
            and not np.array_equal(raw[0], raw[-1]):
        return m
    if not np.array_equal(raw[0], raw[-1]):
        return m[::-1].copy()
    # a loop: keep the counterpart's turning sense
    return m if (_area(raw) > 0) == (_area(other_raw) > 0) else m[::-1].copy()


# --- surface ----------------------------------------------------------------------------
def surface_axis(surface, size: tuple[int, int]) -> tuple[float, bool] | None:
    """(px where LDraw x = 0, LDraw x grows to the right) for a surface in working px, or None."""
    xs, signs = [], []
    for c in surface.cells:
        A = c.affine
        if abs(A[0, 0]) < 1e-9:
            continue
        poly = np.asarray(c.poly, float)
        y = float(poly[:, 1].mean())
        x = -(A[0, 1] * y + A[0, 2]) / A[0, 0]
        if poly[:, 0].min() - 1e-6 <= x <= poly[:, 0].max() + 1e-6:
            xs.append(x)
            signs.append(A[0, 0] > 0)
    if not xs:
        return None
    return float(np.median(xs)), sum(signs) * 2 >= len(signs)


def _axis_to_zero(A: np.ndarray, piece: Polygon, a: float) -> np.ndarray:
    """A with its x row changed by the least linear term in py that maps the piece's stretch of
    the axis to x = 0 (a head cell: nothing; a torso: its slight shear and offset)."""
    seg = piece.intersection(LineString([(a, -1e6), (a, 1e6)]))
    if seg.is_empty or seg.geom_type not in ("LineString", "MultiLineString"):
        return A
    ys = np.array([y for g in getattr(seg, "geoms", [seg]) for _, y in g.coords])
    y0, y1 = float(ys.min()), float(ys.max())
    r0, r1 = (A[0] @ [a, y, 1.0] for y in (y0, y1))
    if max(abs(r0), abs(r1)) < 1e-9 or y1 - y0 < 1e-9:
        return A
    k = (r1 - r0) / (y1 - y0)
    A = A.copy()
    A[0, 1] -= k
    A[0, 2] -= r0 - k * y0
    return A


def symmetric_surface(surface, a: int, master_right: bool):
    """The surface with its master-side cells kept (clipped at the axis, their x row set so the
    axis maps to x = 0) and mirrored over the other side: a mirrored point maps to the
    mirror image of the master point."""
    from .surfaces import Cell
    big = 1e6
    clip = box(a, -big, big, big) if master_right else box(-big, -big, a, big)
    Mx = np.diag([-1.0, 1.0, 1.0])
    Mp = np.array([[-1.0, 0, 2 * a], [0, 1, 0], [0, 0, 1]])
    def kept(poly):
        poly = np.array(poly, float)
        poly[np.abs(poly[:, 0] - a) < 1e-3, 0] = a  # a cell border on the axis lies exactly on it
        g = Polygon(poly).buffer(0).intersection(clip)
        return [p for p in getattr(g, "geoms", [g])
                if not p.is_empty and p.geom_type == "Polygon" and p.bounds[2] - p.bounds[0] >= 1e-3]

    master = []
    for c in surface.cells:
        for piece in kept(c.poly):
            pieces = [(np.array(q.exterior.coords[:-1]), _axis_to_zero(A, q, a))
                      for poly, A in c.pieces for q in kept(poly)] if c.pieces else None
            master.append(Cell(np.array(piece.exterior.coords[:-1]), _axis_to_zero(c.affine, piece, a),
                               c.flip, c.parent, pieces, c.patch))
    mirrored = [Cell(mirror_pts(c.poly, a), Mx @ c.affine @ Mp, c.flip, c.parent,
                     [(mirror_pts(p, a), Mx @ A @ Mp) for p, A in c.pieces] if c.pieces else None, c.patch) for c in master]
    return surface._with(master + mirrored, surface.tex_size)


# --- faces ---------------------------------------------------------------------------------
def mirror_face(face, a: float, cell: int | None):
    pts = mirror_pts(face[1], a)[::-1]
    return (face[0], pts) if cell is None else (face[0], pts, cell)


def mirror_polygon(p: Polygon, a: float) -> Polygon:
    return Polygon(mirror_pts(np.asarray(p.exterior.coords), a), [mirror_pts(np.asarray(r.coords), a) for r in p.interiors])


def _cell_shape(fs) -> tuple:
    """The faces of one cell as {colour: (their corners, their area)}, to compare two sides by."""
    out: dict = {}
    for f in fs:
        pts, area = out.setdefault(int(f[0]), (set(), [0.0]))
        pts.update(map(tuple, np.asarray(f[1], float).tolist()))
        area[0] += abs(_area(np.asarray(f[1], float)))
    return tuple(sorted((c, frozenset(p), round(a[0], 6)) for c, (p, a) in out.items()))


def same_cells(here, here_kinds, there, there_kinds) -> set[int]:
    """Cells whose faces kept around what is kept ("adapt") are the same on both sides: there are
    the mirror side's, in mirrored coordinates. Within a cell that holds nothing kept, the region
    around a kept area has the mirrored regions' outlines on both sides, so it can be the half's:
    the cell borders cut the faces anyway, so no outline is added."""
    def by_cell(fs, ks):
        d: dict = {}
        for f, k in zip(fs, ks):
            if len(f) > 2 and k != "sub":
                d.setdefault(f[2], []).append((f, k))
        return d
    H, T = by_cell(here, here_kinds), by_cell(there, there_kinds)
    out = set()
    for c in set(H) & set(T):
        if all(k == "adapt" for _, k in H[c] + T[c]) and \
                _cell_shape(f for f, _ in H[c]) == _cell_shape(f for f, _ in T[c]):
            out.add(c)
    return out


def plain_kinds(faces, kinds: list[str]) -> list[str]:
    """kinds with every face in a cell that no print touches as "plain": in the part (plain.collapse),
    not the half. A half's face and its mirror copy are plain together or not at all."""
    from .plain import plain_cells
    P = plain_cells(faces)
    subs = [i for i, k in enumerate(kinds) if k == "sub"]
    mirrors = [i for i, k in enumerate(kinds) if k == "mirror"]
    pairs = {(faces[i][2], faces[j][2]) for i, j in zip(subs, mirrors) if len(faces[i]) > 2 and len(faces[j]) > 2}
    changed = True
    while changed:
        changed = False
        for ci, cj in pairs:
            if (ci in P) != (cj in P):
                P.discard(ci)
                P.discard(cj)
                changed = True
    return ["plain" if len(f) > 2 and f[2] in P else k for f, k in zip(faces, kinds)]


def cell_finder(cells: list[Polygon]):
    tree = shapely.STRtree(cells)

    def find(pts: np.ndarray) -> int | None:
        c = shapely.Point(*np.asarray(pts, float).mean(0))
        hits = tree.query(c, predicate="intersects")
        if len(hits):
            return int(hits[0])
        return int(tree.nearest(c))
    return find


# --- LDraw output -------------------------------------------------------------------------
def subpart_name(part_name: str, out_dir: str | None = None) -> str:
    """s\\<part>sNN.dat: the first number the LDraw library doesn't have, or one already in
    out_dir's s folder (a part saved there before keeps its subpart)."""
    import os
    from .ldraw_lib import find_file
    stem = part_name[:-4] if part_name.lower().endswith(".dat") else part_name
    for n in range(1, 100):
        name = f"{stem}s{n:02d}.dat"
        if out_dir and os.path.isfile(os.path.join(out_dir, "s", name)):
            return "s\\" + name
        try:
            taken = find_file("s\\" + name) is not None
        except Exception:  # noqa: BLE001 - no library set up: nothing is taken
            taken = False
        if not taken:
            return "s\\" + name
    raise ValueError(f"no free subpart number for {stem}")


def ref_lines(sub: str) -> list[str]:
    return [f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 {sub}", f"1 16 0 0 0 {MIRROR_X} {sub}"]


def mirror_half(lines: list[str], keep: int, facets=None, eps: float = 1e-3, need: float = 0.95) -> tuple[list[str], list[str]]:
    """(lines for the subpart, lines that stay in the part) for a print written once and drawn
    again mirrored at x = 0, the usual LDraw way (ref_lines): keep (-1 / 1) is the side of x = 0
    whose print is kept. Its lines go into the subpart; the other side's are left out (the mirror
    image is drawn there); ones across the middle or on it stay in the part. facets: the part's
    own faces under the print (LDraw points): the mirror image only lies on the part where the
    kept side's corners have their mirror images on the other, so fewer than need of them having
    one is an error."""
    keep = 1 if keep > 0 else -1
    if facets is not None and len(facets):
        # corner for corner (the two sides may be cut into triangles differently: the same surface)
        V = np.unique(np.round(np.concatenate([np.asarray(t, float).reshape(-1, 3) for t in facets]), 2), axis=0)
        have = {tuple(v) for v in V}
        mine = V[V[:, 0] * keep > eps]
        twins = sum((round(-x + 0.0, 2), y, z) in have for x, y, z in mine.tolist())
        if not len(mine) or twins < need * len(mine):
            raise ValueError(f"Mirror print: the part is not the same on both sides of its middle where the print is "
                             f"({twins} of {len(mine)} corners have a mirror image), so one side's print cannot be drawn mirrored on the other")
    sub, stay = [], []
    for line in lines:
        t = line.split()
        if not t or t[0] not in ("1", "2", "3", "4", "5"):
            stay.append(line)
            continue
        xs = np.array([float(t[2])] if t[0] == "1" else [float(v) for v in t[2:][::3][:int(t[0]) if t[0] != "5" else 2]]) * keep
        if (xs > -eps).all() and (xs > eps).any():
            sub.append(line)
        elif not ((xs < eps).all() and (xs < -eps).any()):
            stay.append(line)
    return sub, stay


def _neg(s: str) -> str:
    return s if s == "0" else (s[1:] if s.startswith("-") else "-" + s)


def mirror_line(line: str) -> str:
    """A type 2-5 line mirrored at x = 0 (its x coordinates negated)."""
    t = line.split()
    if not t or t[0] not in ("2", "3", "4", "5"):
        return line
    v = t[2:]
    return " ".join(t[:2] + [_neg(x) if i % 3 == 0 else x for i, x in enumerate(v)])


def _edge_key(line: str) -> tuple:
    t = line.split()
    a, b = tuple(t[2:5]), tuple(t[5:8])
    return (min(a, b), max(a, b))


def cond_split(sub: list[str], parent: list[str]) -> tuple[list[str], list[str]]:
    """(subpart's own type 5 lines, the part's): the ones inside the half go into the subpart;
    those across the axis or between a half and the part's faces go into the part, once."""
    from .ldraw_out import conditional_lines
    own = conditional_lines(sub)
    have = {_edge_key(l) for l in own} | {_edge_key(mirror_line(l)) for l in own}
    every = conditional_lines(sub + [mirror_line(l) for l in sub] + parent)
    return own, [l for l in every if _edge_key(l) not in have]


def part_files(sub_groups: list[tuple[str, list[str]]], parent_groups: list[tuple[str, list[str]]],
               base: list[str] | None, *, name: str, header, title: str, cond_lines: bool = False,
               meta: list[str] | None = None, out_dir: str | None = None) -> tuple[str, int, dict]:
    """(part text, its face count, the subpart {name, kind, text, faces}) for a symmetric part.
    out_dir: where it will be saved, for the subpart's number (subpart_name)."""
    from .ldraw_out import PartHeader, part_text
    sub_name = subpart_name(name, out_dir)
    sub_lines = [l for _, fl in sub_groups for l in fl]
    par_lines = [l for _, fl in parent_groups for l in fl]
    own, cross = cond_split(sub_lines, par_lines) if cond_lines else ([], [])
    h = header or PartHeader()
    full_title = h.title or title
    sh = PartHeader(title=f"~{full_title} - Half", name=sub_name, author=h.author, username=h.username,
                    org="Unofficial_Subpart", license=h.license)
    sub_text, n_sub = part_text(sub_groups + ([("Conditional lines where the print follows a curve", own)] if own else []),
                                header=sh, cond_lines=False)
    groups = parent_groups + ([("Conditional lines where the print follows a curve", cross)] if cross else [])
    text, n = part_text(groups, title=title, name=name, header=header, meta=meta,
                        base_lines=(base or []) + ref_lines(sub_name),
                        cond_lines=False)
    n -= len(cross)
    n_sub -= len(own)
    return text, n + 2 * n_sub, {"name": sub_name, "kind": "subpart", "text": sub_text, "faces": n_sub}


def split_faces(faces, kinds: list[str]) -> tuple[list, list]:
    """(faces for the subpart, faces for the part); mirrored faces are left out."""
    sub = [f for f, k in zip(faces, kinds) if k == "sub"]
    par = [f for f, k in zip(faces, kinds) if k in ("parent", "adapt", "plain")]
    return sub, par


def side_lines(res, mapper, main_color: int | None = None, prims=None) -> tuple[list[str], list[str]]:
    """(subpart face lines, part lines) for one side's pipeline.Result; without symmetry
    (or nothing symmetric found) everything goes into the part. Plain cells go into the
    part, as primitives where they fit (plain.collapse)."""
    from .ldraw_out import face_lines
    from .plain import collapse
    sym = res.symmetry
    if sym is None or "sub" not in sym.kinds:
        keep, extra = collapse(res.faces, res.surface, main_color)
        return [], extra + face_lines(keep, mapper, main_color=main_color, prims=prims)
    sub, par = split_faces(res.faces, sym.kinds)
    cells = {f[2] for f, k in zip(res.faces, sym.kinds) if k == "plain"}
    par, extra = collapse(par, res.surface, main_color, cells=cells)
    return face_lines(sub, mapper, main_color=main_color), extra + face_lines(par, mapper, main_color=main_color)


def flat_mapper(res, placement):
    """The tile mapping for a flat Result, shifted so a symmetric one's axis lands on x = 0."""
    shift = res.work_w / 2 - (res.symmetry.axis if res.symmetry else res.work_w / 2)

    def mapper(p, _c):
        q = np.array(p, float)
        q[:, 0] += shift
        return placement.map(q, res.work_w, res.work_h)
    return mapper


def write_files(folder: str, files: list[tuple[str, str]]):
    """Write (LDraw name, text) pairs into folder; "s\\x.dat" goes into its s subfolder."""
    import os
    for name, text in files:
        path = os.path.join(folder, *name.replace("\\", "/").split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\r\n") as f:
            f.write(text)
