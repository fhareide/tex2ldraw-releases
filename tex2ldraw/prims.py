"""Flat LDraw primitives (discs and rings) for round shapes in a print.

An island outline (a closed chain: a loop with no junction) that follows an
ellipse within the tolerance is replaced by the exact vertices of a disc
primitive, 16 segments (p\\4-4disc.dat), or 48 (p\\48\\4-4disc.dat) where 16
straight edges would sag off the outline by more than the tolerance. Both regions use those vertices, so the mesh stays
crack-free. Where a region is then exactly a disc, or exactly the band
between two concentric loops whose radii match a ring primitive
(4-4ringN: inner radius N, outer N+1) or two stacked ones (ratios multiply),
it is written as type 1 lines instead of its triangles. Everything else is triangulated against the snapped
vertices as usual.

Fits are made in working px; an ellipse there is a circle or an ellipse on
the part, and a type 1 line takes either (its matrix maps the unit disc).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np


SAG = 1.5  # 16 segments while their sag (at the widest axis) is at most SAG x the outline tolerance


@dataclass
class Fit:
    """An ellipse in working px: c + A @ (cos t, sin t); A's columns are the primitive's x and z."""
    c: np.ndarray
    A: np.ndarray
    segs: int = 16
    # (inner chain, [N, ...]) when this loop is the outside of a ring: ring N, or rings
    # stacked outside in (each one's inside is the next one's outside) for other ratios
    ring: tuple[int, list[int]] | None = None

    def radius(self) -> float:
        return float(np.sqrt(abs(np.linalg.det(self.A))))

    def ring_points(self, like: np.ndarray) -> np.ndarray:
        """The primitive's vertices, closed, wound like the loop `like`."""
        t = 2 * np.pi * np.arange(self.segs) / self.segs
        p = self.c + np.c_[np.cos(t), np.sin(t)] @ self.A.T
        if np.sign(_area(p)) != np.sign(_area(like)):
            p = p[::-1]
        return np.vstack([p, p[:1]])


@dataclass
class Prim:
    """One type 1 line in place of a region's faces."""
    code: int
    name: str            # e.g. "4-4disc.dat", "48\\4-4ring3.dat"
    c: np.ndarray        # working px
    A: np.ndarray        # working px per primitive unit (x, z columns)
    cell: int | None
    faces: list = field(default_factory=list)  # the face tuples it replaces


def _area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


@lru_cache(maxsize=None)
def _available(lib: str) -> dict[int, frozenset]:
    """Ring numbers N with a 4-4ringN primitive, per segment count (0 = disc present)."""
    from .library import listdir
    out = {}
    for segs, sub in ((8, os.path.join("p", "8")), (16, "p"), (48, os.path.join("p", "48"))):
        names = {n.lower() for n, _ in listdir(sub, lib, unofficial=False)}  # a written part needs only official ones
        rings = {int(n[7:-4]) for n in names if n.startswith("4-4ring") and n[7:-4].isdigit()}
        out[segs] = frozenset(rings | ({0} if "4-4disc.dat" in names else set()))
    return out


def available(lib: str | None = None) -> dict[int, frozenset]:
    from .config import ldraw_dir
    return _available(lib or ldraw_dir())


def prim_name(segs: int, n: int = 0) -> str:
    base = f"4-4ring{n}.dat" if n else "4-4disc.dat"
    return base if segs == 16 else f"{segs}\\{base}"


RESOLUTIONS = ("16/48", "8/16", "8", "16", "48")  # Options.prim_segments


def resolution(value: str | int | None) -> tuple[int, ...]:
    """Segment counts to use, smallest first: "16/48" (auto, the default), "8/16" (auto, low),
    or one of "8", "16", "48" (p\\8, p, p\\48 only)."""
    v = str(value or "16/48")
    if v not in RESOLUTIONS:
        raise ValueError(f"primitive resolution {v!r}: one of {', '.join(RESOLUTIONS)}")
    return tuple(int(x) for x in v.split("/"))


def fit_loop(pts: np.ndarray, tol: float, min_r: float, avail: dict,
             res: tuple[int, ...] = (16, 48)) -> Fit | None:
    """The ellipse a closed lattice loop follows within tol px, or None.

    min_r: smallest semi-axis kept. res: the segment counts allowed, smallest
    first (see resolution()): the smallest whose edges sag off the shape by
    at most SAG x tol, else the largest (more segments put more vertices on
    the neighbouring regions too, so only where needed).
    Nearly round fits become circles and nearly axis-aligned ones are aligned,
    so the type 1 line comes out as a plain scale where it can.
    """
    res = tuple(s for s in res if 0 in avail.get(s, ()))
    if len(pts) < 24 or not res:
        return None
    p = pts[:-1] if np.allclose(pts[0], pts[-1]) else pts
    # Edge midpoints, lightly smoothed round the loop: the staircase is gone, the shape is not.
    q = (p + np.roll(p, -1, 0)) / 2
    for _ in range(2):
        q = 0.25 * np.roll(q, 1, 0) + 0.5 * q + 0.25 * np.roll(q, -1, 0)
    try:
        (cx, cy), (w, h), ang = cv2.fitEllipseDirect(q.astype(np.float32))
    except cv2.error:
        return None
    a, b = w / 2, h / 2
    if not (np.isfinite(a) and np.isfinite(b)) or min(a, b) < min_r or max(a, b) > 4 * min(a, b):
        return None
    c = np.array([cx, cy], float)
    if abs(a - b) <= 0.03 * max(a, b):
        r = (a + b) / 2
        A = np.diag([r, r])
    else:
        t = np.radians(ang)
        k = round(ang / 90.0)
        if abs(ang - 90 * k) <= 3:  # aligned with the texture's axes
            A = np.diag([a, b] if k % 2 == 0 else [b, a])
        else:
            A = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([a, b])
    fit = Fit(c, A, res[-1])
    if deviation(fit, q, smooth=True) > tol:  # not an ellipse
        return None
    r = float(np.linalg.norm(A, 2))
    fit.segs = next(s for s in res if s == res[-1] or r * (1 - np.cos(np.pi / s)) <= SAG * tol)
    return fit


def ring_steps(k: float, rings, r_out: float, tol: float) -> list[list[int]]:
    """Ways to make a ring whose inner radius is k x the outer from stock rings, best first.

    Ring N alone gives k = N / (N + 1); two stacked rings give the product of
    theirs. Kept are the ones putting the inner edge within tol px of where
    it should be: fewest rings first, then the closest.
    """
    ns = sorted(n for n in rings if n > 0)
    cands = [(abs(n / (n + 1) - k) * r_out, [n]) for n in ns]
    cands += [(abs(a / (a + 1) * b / (b + 1) - k) * r_out, [a, b]) for i, a in enumerate(ns) for b in ns[i:]]
    return [steps for err, steps in sorted(cands, key=lambda c: (len(c[1]), c[0])) if err <= tol]


def deviation(fit: Fit, q: np.ndarray, smooth: bool = False) -> float:
    """How far (px, 98th percentile) the points q lie off the fit's polygon outline
    (smooth: off the ellipse itself)."""
    u = (q - fit.c) @ np.linalg.inv(fit.A).T
    r = np.hypot(u[:, 0], u[:, 1])
    t = np.arctan2(u[:, 1], u[:, 0])
    # Radius of the N-gon in unit space at angle t (vertex at 1, edge midpoints at cos(pi/N)).
    half = np.pi / fit.segs
    d = np.mod(t, 2 * half) - half
    poly_r = 1.0 if smooth else np.cos(half) / np.cos(d)
    scale = np.linalg.norm(np.c_[np.cos(t), np.sin(t)] @ fit.A.T, axis=1)
    return float(np.percentile(np.abs(r - poly_r) * scale, 98))


def pair_rings(fits: dict[int, Fit], loops: dict[int, np.ndarray], tol: float, avail: dict,
               res: tuple[int, ...] = (16, 48)) -> None:
    """Snap concentric loops that make a ring of stock primitives onto one centre and frame.

    Works from the largest loop inwards, each loop pairing with the largest one
    inside it: the inner loop takes the outer one's centre, axes and segments,
    scaled by the ring's ratio (ring_steps: one ring, or two stacked), when it
    still follows its outline within tol. A ring size the outer loop's
    segment count lacks may move both loops up to a larger count of res
    (p\\8 has few rings), unless the outer loop is itself the inside of a
    bigger ring already.
    """
    order = sorted(fits, key=lambda i: -fits[i].radius())
    taken = set()
    for i, o in enumerate(order):
        fo = fits[o]
        for n in order[i + 1:]:
            if n in taken:
                continue
            fi = fits[n]
            if np.hypot(*(fi.c - fo.c)) > tol:
                continue
            k = fi.radius() / fo.radius()
            if k >= 1:
                continue
            lp = loops[n]
            q = (lp + np.roll(lp, -1, 0)) / 2
            for segs in ([fo.segs] if o in taken else [s for s in res if s >= fo.segs]):
                for steps in ring_steps(k, avail.get(segs, ()), fo.radius(), tol):
                    cand = Fit(fo.c.copy(), fo.A * np.prod([s / (s + 1) for s in steps]), segs)
                    if deviation(cand, q, smooth=True) <= tol:
                        fits[n] = cand
                        fo.segs, fo.ring = segs, (n, steps)
                        taken.add(n)
                        break
                if n in taken:
                    break
            break  # only the largest loop inside pairs with this one


def find_fits(chains, by_region: list[list[int]], tol: float, min_r: float,
              lib: str | None = None, res: tuple[int, ...] = (16, 48)) -> dict[int, Fit]:
    """Ellipse fits for the closed chains (by chain index) that will become a primitive.

    A loop is only kept when a region next to it is bounded by it alone (a
    disc) or by it and the loop it pairs with as a ring: snapping any other
    loop would add vertices to its neighbours and write no primitive.
    """
    avail = available(lib)
    fits, loops = {}, {}
    for ci, c in enumerate(chains):
        if not c.closed:
            continue
        f = fit_loop(c.points, tol, min_r, avail, res)
        if f is not None:
            fits[ci] = f
            loops[ci] = c.points[:-1] if np.allclose(c.points[0], c.points[-1]) else c.points
    pair_rings(fits, loops, tol, avail, res)
    rings = {(o, f.ring[0]) for o, f in fits.items() if f.ring and f.ring[0] in fits}

    def used(ci: int) -> bool:
        for r in (chains[ci].left, chains[ci].right):
            if r < 0:
                continue
            cis = by_region[r]
            if cis == [ci] or (len(cis) == 2 and any(set(cis) == set(p) and ci in p for p in rings)):
                return True
        return False
    return {ci: f for ci, f in fits.items() if used(ci)}


def region_prims(fits: dict[int, Fit], by_region: list[list[int]], polys, faces, owners,
                 region_codes, cells=None) -> list[Prim]:
    """The regions that are exactly a disc or a ring of the fits, as primitives
    (a ring of two stacked primitives is two Prims with the same faces).

    owners[i] is the region of faces[i]. With surface cells (shapely polygons),
    only a region lying wholly inside one cell is a primitive: elsewhere it
    would not be flat, or would reach past the part.
    """
    by_owner: dict[int, list] = {}
    for f, r in zip(faces, owners):
        by_owner.setdefault(r, []).append(f)
    out = []
    for r, cis in enumerate(by_region):
        p = polys[r]
        fs = by_owner.get(r)
        if p is None or not fs or len({f[2] if len(f) > 2 else None for f in fs}) != 1:
            continue
        cell = fs[0][2] if len(fs[0]) > 2 else None
        if cells is not None and (cell is None or not cells[cell].buffer(1e-6).contains(p)):
            continue
        if len(cis) == 1 and cis[0] in fits and not p.interiors:
            f = fits[cis[0]]
            out.append(Prim(int(region_codes[r]), prim_name(f.segs), f.c, f.A, cell, fs))
        elif len(cis) == 2 and len(p.interiors) == 1:
            a, b = cis
            for o, i in ((a, b), (b, a)):
                f = fits.get(o)
                if f is not None and f.ring and f.ring[0] == i and i in fits:
                    A = f.A
                    for N in f.ring[1]:  # stacked rings share the region's faces: all or none are written
                        out.append(Prim(int(region_codes[r]), prim_name(f.segs, N), f.c, A / (N + 1), cell, fs))
                        A = A * N / (N + 1)
                    break
    return out


@lru_cache(maxsize=None)
def _front(path: str) -> tuple[np.ndarray, bool]:
    """(first face's vertices, wound CCW) of a primitive file: its printed side."""
    from .library import read_text
    ccw = True
    for line in read_text(path).splitlines():
        t = line.split()
        if t[:3] == ["0", "BFC", "CERTIFY"] and len(t) > 3:
            ccw = t[3].upper() == "CCW"
        elif t and t[0] in ("3", "4"):
            return np.array(t[2:11], float).reshape(3, 3), ccw
    raise ValueError(f"{path}: no faces")


def _num(x: float, digits: int) -> str:
    s = f"{round(float(x), digits):.{digits}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def prim_line(prim: Prim, mapper, code: int, digits: int = 3, lib: str | None = None) -> str:
    """The type 1 line: origin and x/z axes from mapper(points, cell); y is the plane normal,
    signed so the primitive shows the same side as the pattern's own faces."""
    from .config import ldraw_dir
    c = prim.c
    # One point at a time: a mirroring cell's map reverses the order of what it is given.
    o, x, z = (mapper(np.array([q]), prim.cell)[0] for q in (c, c + prim.A[:, 0], c + prim.A[:, 1]))
    ex, ez = x - o, z - o
    n = np.cross(ex, ez)
    n /= np.linalg.norm(n) or 1.0
    # Our faces show the side where a px triangle with positive shoelace area reads clockwise.
    ref = mapper(np.array([c, c + (1.0, 0.0), c + (0.0, 1.0)]), prim.cell)
    want = np.cross(ref[1] - ref[0], ref[2] - ref[0])
    from .library import find
    path = find(os.path.join("p", prim.name.replace("\\", os.sep)), lib or ldraw_dir())
    if path is None:
        raise FileNotFoundError(f"p/{prim.name} is not in the LDraw library")
    tri, ccw = _front(path)
    for sign in (1.0, -1.0):
        M = np.c_[ex, sign * n, ez]
        w = tri @ M.T
        cw = ccw == (np.linalg.det(M) < 0)  # CCW turned inside out by a mirroring matrix reads CW
        if not cw:
            w = w[::-1]
        if np.dot(np.cross(w[1] - w[0], w[2] - w[0]), want) > 0:
            break
    M = np.where(np.abs(M) < 1e-4 * np.abs(M).max(), 0.0, M)  # a mapping's float noise, not a shear
    vals = [*o, *M.ravel()]
    return f"1 {code} " + " ".join(_num(v, digits if i < 3 else 6) for i, v in enumerate(vals)) + f" {prim.name}"
