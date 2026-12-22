"""Clean up a part's own mesh before it is written as an LDraw part (releases issue #43).

LEGO's meshes are cut finely for smooth shading and keep corners a hair apart where their
pieces meet. weld() makes corners closer than a distance one; simplify() then takes corners
out by edge collapse with quadric error metrics (Garland and Heckbert 1997) while the surface
moves by less than a set distance. Open edges, the borders between colour regions and hard
edges (sharper than an angle) are held: a corner on them only moves along them.

A mesh here is (V, F, R): corners (n, 3), triangles (m, 3) as corner indices, and a region
number per triangle (its colour object).
"""
from __future__ import annotations

import heapq

import numpy as np


def from_tris(tris: np.ndarray, region: np.ndarray | None = None, weld: float = 1e-4):
    """(V, F, R) from a triangle soup (m, 3, 3), corners closer than weld made one."""
    tris = np.asarray(tris, float).reshape(-1, 3, 3)
    R = np.zeros(len(tris), int) if region is None else np.asarray(region, int)
    V = tris.reshape(-1, 3)
    F = np.arange(len(V)).reshape(-1, 3)
    return weld_mesh(V, F, R, weld)


def weld_mesh(V: np.ndarray, F: np.ndarray, R: np.ndarray, dist: float):
    """Corners closer than dist made one (each cluster at its first corner's place); triangles
    left with two corners alike dropped, and corners no triangle uses."""
    from scipy.spatial import cKDTree
    V = np.asarray(V, float)
    parent = np.arange(len(V))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    if dist > 0 and len(V) > 1:
        for i, j in sorted(cKDTree(V).query_pairs(dist)):
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    root = np.array([find(i) for i in range(len(V))])
    F = root[np.asarray(F, int)]
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F, R = F[ok], np.asarray(R)[ok]
    # the same triangle twice (either winding): once
    seen, keep = set(), []
    for i, f in enumerate(F):
        k = (frozenset(f.tolist()), int(R[i]))
        keep.append(k not in seen)
        seen.add(k)
    F, R = F[np.array(keep, bool)] if len(F) else F, R[np.array(keep, bool)] if len(R) else R
    used = np.unique(F)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    return V[used], remap[F], R


def _plane(p0, p1, p2):
    n = np.cross(p1 - p0, p2 - p0)
    L = np.linalg.norm(n)
    if L < 1e-12:
        return None
    n = n / L
    return np.r_[n, -n @ p0]


def _quadric(plane, w=1.0):
    return w * np.outer(plane, plane)


def simplify(V: np.ndarray, F: np.ndarray, R: np.ndarray, max_error: float, *,
             keep: float = 0.0, hard_angle: float = 60.0, hold: float = 1e6):
    """(V, F, R) with corners collapsed while each stays within max_error (LDU) of the planes
    of the faces it stood for, down to no fewer than keep (0 to 1) of the triangles.

    Open edges, colour region borders and edges sharper than hard_angle (degrees between
    the faces' normals) get planes across them weighted by hold, so corners on them only move
    along them. A collapse that turns a face over, pinches the surface (more than the two
    faces of the edge share its corners) or leaves a sliver is skipped."""
    V = np.asarray(V, float).copy()
    F = np.asarray(F, int).copy()
    R = np.asarray(R, int).copy()
    if max_error <= 0 or not len(F):
        return V, F, R
    nv, nf = len(V), len(F)
    alive = np.ones(nf, bool)
    vfaces = [set() for _ in range(nv)]
    for i, f in enumerate(F):
        for v in f:
            vfaces[v].add(i)
    planes = [_plane(*V[f]) for f in F]
    Q = np.zeros((nv, 4, 4))
    for i, f in enumerate(F):
        if planes[i] is not None:
            for v in f:
                Q[v] += _quadric(planes[i])
    # edges and their faces
    efaces: dict = {}
    for i, f in enumerate(F):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            efaces.setdefault((min(a, b), max(a, b)), []).append(i)
    cos_hard = np.cos(np.radians(hard_angle))
    held_v, held_e = set(), set()
    for (a, b), fs in efaces.items():
        held = len(fs) != 2 or R[fs[0]] != R[fs[1]]
        if not held and planes[fs[0]] is not None and planes[fs[1]] is not None:
            held = float(planes[fs[0]][:3] @ planes[fs[1]][:3]) < cos_hard
        if not held:
            continue
        held_v |= {a, b}
        held_e.add((a, b))
        d = V[b] - V[a]
        L = np.linalg.norm(d)
        for i in fs:
            if planes[i] is None or L < 1e-12:
                continue
            n = np.cross(d, planes[i][:3])  # across the edge, in the face's plane
            n /= np.linalg.norm(n) or 1.0
            q = _quadric(np.r_[n, -n @ V[a]], hold)
            Q[a] += q
            Q[b] += q
    stamp = np.zeros(nv, int)
    members = [[i] for i in range(nv)]  # the original corners each corner stands for
    V0 = V.copy()
    target = max(int(np.ceil(keep * nf)), 1)
    # the quadrics add up every plane a corner stood for, so their error runs about twice the
    # surface's real move (measured on LEGO meshes): compared at twice the distance
    limit = 4 * max_error * max_error

    def best(a, b):
        q = Q[a] + Q[b]
        ha, hb = a in held_v, b in held_v
        if ha and hb:  # both on held edges: only along one, onto either end
            if (min(a, b), max(a, b)) not in held_e:
                return np.inf, V[a]
            cands = [V[a], V[b]]
        elif ha or hb:  # one: the other comes to it
            cands = [V[a] if ha else V[b]]
        else:
            cands = [V[a], V[b], (V[a] + V[b]) / 2]
        A = q[:3, :3]
        if not (ha or hb) and abs(np.linalg.det(A)) > 1e-9:
            x = np.linalg.solve(A, -q[:3, 3])
            if np.linalg.norm(x - (V[a] + V[b]) / 2) <= np.linalg.norm(V[b] - V[a]):
                cands.append(x)
        out = None
        for x in cands:
            h = np.r_[x, 1.0]
            c = max(float(h @ q @ h), 0.0)
            if out is None or c < out[0]:
                out = (c, x)
        return out

    heap = []

    def push(a, b):
        c, x = best(a, b)
        if c <= limit:
            heapq.heappush(heap, (c, a, b, stamp[a], stamp[b], tuple(x)))
    for a, b in efaces:
        push(a, b)

    def neighbours(v):
        return {w for i in vfaces[v] for w in F[i] if w != v}

    count = nf
    while heap and count > target:
        c, a, b, sa, sb, x = heapq.heappop(heap)
        if stamp[a] != sa or stamp[b] != sb or not (vfaces[a] and vfaces[b]):
            continue
        shared = vfaces[a] & vfaces[b]
        if not shared or count - len(shared) < target:
            continue
        # link condition: the corners both reach are those across the edge's faces
        across = {w for i in shared for w in F[i] if w not in (a, b)}
        if (neighbours(a) & neighbours(b)) != across:
            continue
        x = np.asarray(x)
        ok = True
        for v in (a, b):
            for i in vfaces[v] - shared:
                f = F[i]
                old = V[f]
                new = np.array([x if w in (a, b) else V[w] for w in f])
                n0 = np.cross(old[1] - old[0], old[2] - old[0])
                n1 = np.cross(new[1] - new[0], new[2] - new[0])
                L0, L1 = np.linalg.norm(n0), np.linalg.norm(n1)
                if L1 < 1e-9 or n0 @ n1 < 0.2 * L0 * L1:
                    ok = False
                    break
                # no sliver: its area against its longest side squared
                e = max(np.linalg.norm(new[k] - new[(k + 1) % 3]) for k in range(3))
                if L1 / 2 < 0.02 * e * e:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        # the surface really within max_error of every original corner the two stand for
        fan = [np.array([x if w in (a, b) else V[w] for w in F[i]]) for i in (vfaces[a] | vfaces[b]) - shared]
        if fan:
            from .geomdump import _closest_on_tris
            T = np.array(fan)
            P = V0[members[a] + members[b]]
            _, d2 = _closest_on_tris(P[:, None, :], T[None, :, 0], T[None, :, 1], T[None, :, 2])
            if float(d2.min(1).max()) > max_error * max_error:
                continue
        # collapse b into a, at x
        members[a] += members[b]
        if b in held_v:
            held_v.add(a)
            for w in neighbours(b):
                if (min(b, w), max(b, w)) in held_e:
                    held_e.add((min(a, w), max(a, w)))
        V[a] = x
        Q[a] = Q[a] + Q[b]
        for i in shared:
            alive[i] = False
            count -= 1
            for w in F[i]:
                vfaces[w].discard(i)
        for i in list(vfaces[b]):
            F[i] = [a if w == b else w for w in F[i]]
            vfaces[a].add(i)
        vfaces[b] = set()
        stamp[a] += 1
        stamp[b] += 1
        for w in neighbours(a):
            push(min(a, w), max(a, w))
    F, R = F[alive], R[alive]
    used = np.unique(F)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    return V[used], remap[F], R


def to_tris(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return np.asarray(V)[np.asarray(F)]


# ---------- edits by hand (Parts mode) ----------
# Each edit names its corners by place (LDraw coordinates), not by number, so the edits still
# find their corners when the mesh is cleaned up again with other settings. An edit whose
# corners are no longer there (reduced away) is left out and counted.

FIND = 0.01  # LDU: how near a corner must be to the place an edit names


def _near(V: np.ndarray, p) -> int:
    """The corner at p (within FIND), or -1."""
    if not len(V):
        return -1
    d = np.linalg.norm(V - np.asarray(p, float), axis=1)
    i = int(np.argmin(d))
    return i if d[i] <= FIND else -1


def apply_edits(V: np.ndarray, F: np.ndarray, R: np.ndarray, edits: list[dict]):
    """(V, F, R, missed) with the edits made in order:
    move {at, to}: the corner at `at` moved to `to` (onto another corner: the two are one);
    merge {at, to}: the corner at `at` moved onto the corner at `to`;
    flip {a, b}: the two triangles on edge a-b split along their other diagonal;
    delete {tri: [p, q, r, ...]}: the triangles with all their corners among these left out
    (three for a triangle, four for a quad's two).
    Edge-line edits (op "edge") are for edge_edits, after the faces are written."""
    V, F, R = np.array(V, float), np.array(F, int).reshape(-1, 3), np.array(R, int)
    missed = 0
    for e in edits or []:
        op = e.get("op")
        try:
            if op in ("move", "merge"):
                i = _near(V, e["at"])
                to = np.asarray(e["to"], float)
                if op == "merge":
                    j = _near(V, to)
                    to = V[j] if j >= 0 else None
                if i < 0 or to is None or to.shape != (3,) or not np.isfinite(to).all():
                    missed += 1
                    continue
                V[i] = to
                V, F, R = weld_mesh(V, F, R, 1e-6)  # onto another corner: one corner, its flattened triangles gone
            elif op == "flip":
                a, b = _near(V, e["a"]), _near(V, e["b"])
                on = [k for k in range(len(F)) if a in F[k] and b in F[k]] if a >= 0 and b >= 0 else []
                if len(on) != 2 or R[on[0]] != R[on[1]]:
                    missed += 1
                    continue
                f1, f2 = (F[k].tolist() for k in on)
                if f1[(f1.index(a) + 1) % 3] != b:  # f1 runs a -> b
                    f1, f2 = f2, f1
                c = next(v for v in f1 if v not in (a, b))
                d = next(v for v in f2 if v not in (a, b))
                if c == d or any(c in f and d in f for f in F.tolist()):
                    missed += 1  # the other diagonal is an edge already: a flip would fold the mesh
                    continue
                F[on[0]], F[on[1]] = (c, a, d), (d, b, c)
            elif op == "delete":
                ids = {_near(V, p) for p in e["tri"]}
                gone = np.array([-1 not in ids and set(f.tolist()) <= ids for f in F], bool)
                if not gone.any():
                    missed += 1
                    continue
                F, R = F[~gone], R[~gone]
        except (KeyError, TypeError, ValueError, IndexError):
            missed += 1
    return V, F, R, missed
