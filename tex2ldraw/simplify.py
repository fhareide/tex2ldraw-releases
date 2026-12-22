"""Chain simplification: corner detection, staircase smoothing, Douglas-Peucker."""
from __future__ import annotations

import numpy as np


def find_corners(pts: np.ndarray, k: int, max_angle_deg: float) -> list[int]:
    """Interior indices where the chain turns sharply over a window of k points."""
    n = len(pts)
    if n < 2 * k + 1:
        return []
    i = np.arange(k, n - k)
    a = pts[i - k] - pts[i]
    b = pts[i + k] - pts[i]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    cand = ang < max_angle_deg
    corners = []
    j = 0
    while j < len(i):
        if not cand[j]:
            j += 1
            continue
        s = j
        while j < len(i) and cand[j]:
            j += 1
        best = s + int(np.argmin(ang[s:j]))  # sharpest point of this run
        corners.append(int(i[best]))
    return corners


def smooth_piece(pts: np.ndarray, iterations: int) -> np.ndarray:
    """Replace the lattice staircase by edge midpoints, then Laplacian-smooth.

    Endpoints never move, so pieces stay attached to corners and junctions.
    """
    if len(pts) <= 2:
        return pts.copy()
    mids = (pts[:-1] + pts[1:]) / 2
    q = np.vstack([pts[:1], mids, pts[-1:]])
    for _ in range(iterations):
        q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
    return q


def douglas_peucker(pts: np.ndarray, tol: float) -> np.ndarray:
    n = len(pts)
    if n <= 2:
        return pts.copy()
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        seg = pts[e] - pts[s]
        L = np.hypot(*seg)
        rel = pts[s + 1:e] - pts[s]
        if L < 1e-12:
            d = np.hypot(rel[:, 0], rel[:, 1])
        else:
            d = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / L
        m = int(np.argmax(d))
        if d[m] > tol:
            idx = s + 1 + m
            keep[idx] = True
            stack += [(s, idx), (idx, e)]
    return pts[keep]


def simplify_chain(pts: np.ndarray, closed: bool, *, tol: float, corner_k: int,
                   corner_angle: float, smooth_iters: int) -> np.ndarray:
    """Simplify one lattice chain; endpoints (junctions) are kept exactly."""
    if closed:
        # Anchor the loop at its start and at the point farthest from it.
        far = int(np.argmax(np.hypot(*(pts - pts[0]).T)))
        a = simplify_chain(pts[:far + 1], False, tol=tol, corner_k=corner_k,
                           corner_angle=corner_angle, smooth_iters=smooth_iters)
        b = simplify_chain(pts[far:], False, tol=tol, corner_k=corner_k,
                           corner_angle=corner_angle, smooth_iters=smooth_iters)
        return np.vstack([a, b[1:]])
    if smooth_iters <= 0 and tol <= 0:
        return pts.copy()
    cuts = [0] + find_corners(pts, corner_k, corner_angle) + [len(pts) - 1]
    out = [pts[:1]]
    for s, e in zip(cuts[:-1], cuts[1:]):
        piece = smooth_piece(pts[s:e + 1], smooth_iters)
        out.append(douglas_peucker(piece, tol)[1:] if tol > 0 else piece[1:])
    res = np.vstack(out)
    # Drop exact duplicates that smoothing can create on very short pieces.
    keep = np.ones(len(res), bool)
    keep[1:] = np.any(np.abs(np.diff(res, axis=0)) > 1e-9, axis=1)
    keep[-1] = True
    return res[keep]
