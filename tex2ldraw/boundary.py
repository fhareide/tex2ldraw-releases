"""Shared boundary graph on the pixel-corner lattice.

Every boundary between two regions is traced once as a chain of lattice
points running between junctions (points where three or more regions, or a
region and the image border, meet). Both neighbouring regions later reuse
the same simplified chain, so their polygons share every vertex and the
final mesh has no cracks or T-junctions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OUTSIDE = -1


@dataclass
class Chain:
    points: np.ndarray  # (n, 2) float lattice coords as (x, y), y down
    left: int           # region on the left when walking points in order (screen sense)
    right: int
    closed: bool        # loop with no junction (an island inside one region)


def trace_chains(labels: np.ndarray) -> list[Chain]:
    H, W = labels.shape
    P = np.full((H + 2, W + 2), OUTSIDE, np.int32)
    P[1:-1, 1:-1] = labels
    hb = P[0:H + 1, 1:W + 1] != P[1:H + 2, 1:W + 1]   # (H+1, W)
    vb = P[1:H + 1, 0:W + 1] != P[1:H + 1, 1:W + 2]   # (H, W+1)

    W1 = W + 1
    hi, hj = np.nonzero(hb)
    vi, vj = np.nonzero(vb)
    nh = len(hi)
    # Edge e: endpoints (a, b) as vertex ids; label left when walking a -> b.
    ea = np.concatenate([hi * W1 + hj, vi * W1 + vj])
    eb = np.concatenate([hi * W1 + hj + 1, (vi + 1) * W1 + vj])
    left_ab = np.concatenate([P[hi, hj + 1], P[vi + 1, vj + 1]])   # above / right pixel
    left_ba = np.concatenate([P[hi + 1, hj + 1], P[vi + 1, vj]])   # below / left pixel
    n_edges = len(ea)

    deg = np.bincount(np.concatenate([ea, eb]), minlength=(H + 1) * W1)
    junction = deg != 2
    for v in (0, W, H * W1, H * W1 + W):  # keep image corners fixed
        junction[v] = True

    adj: dict[int, list[int]] = {}
    for e in range(n_edges):
        adj.setdefault(int(ea[e]), []).append(e)
        adj.setdefault(int(eb[e]), []).append(e)

    visited = np.zeros(n_edges, bool)
    chains: list[Chain] = []

    def walk(start: int, e: int, stop_at: int | None) -> Chain:
        forward = ea[e] == start
        left = int(left_ab[e] if forward else left_ba[e])
        right = int(left_ba[e] if forward else left_ab[e])
        pts = [start]
        cur = int(eb[e] if forward else ea[e])
        visited[e] = True
        prev = e
        while not junction[cur] and cur != stop_at:
            pts.append(cur)
            nxt = next(x for x in adj[cur] if x != prev)
            visited[nxt] = True
            cur = int(eb[nxt] if ea[nxt] == cur else ea[nxt])
            prev = nxt
        pts.append(cur)
        ids = np.array(pts)
        xy = np.stack([ids % W1, ids // W1], 1).astype(np.float64)
        return Chain(xy, left, right, closed=stop_at is not None)

    for v in np.nonzero(junction & (deg > 0))[0]:
        for e in adj.get(int(v), []):
            if not visited[e]:
                chains.append(walk(int(v), e, None))
    for e in np.nonzero(~visited)[0]:
        if not visited[e]:
            start = int(ea[e])
            chains.append(walk(start, int(e), start))
    return chains
