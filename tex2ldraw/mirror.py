"""Left/right mirror symmetry of a mould's own mesh, for shared bases (bases.py).

LEGO's meshes of animals and the like are only nearly symmetric: mirrored across the
part's middle (LDraw x = c) a vertex lands up to a few tenths of an LDU off its partner, and
the triangulations differ (a quad split along the other diagonal). Mirroring a print onto
such a mesh would leave cracks, so the mesh itself is made symmetric where it nearly is:

1. Every vertex finds its partner, the vertex nearest its mirror image within `tol` LDU
   (both must pick each other); a vertex on the middle is its own partner. Vertices on an
   open border of the object stay put (another object meets them there).
2. The mirror zone is the largest set of triangles whose corners all have partners and whose
   border is its own mirror image, edge for edge (triangles are dropped along any border edge
   whose mirror is not one, until none is left). `keep` triangles stay out. A `force`
   triangle's corners pair with the vertices nearest their mirror images within `force_tol`,
   whatever those picked themselves, and so do the triangles its mirror image overlaps: a
   triangle next to the zone clicked by hand is made symmetric with it.
3. Each partner on the far ("other") side moves onto the mirror image of its master-side
   vertex, so every triangle, in the zone or not, keeps meeting its neighbours.
4. The zone is rebuilt: its master-side part (triangles crossing the middle cut there) and
   that part mirrored. Its border matches what was there vertex for vertex, so nothing
   cracks (a border edge across the middle gets a point in it). Each mirrored triangle takes
   its texture map from LEGO's triangle under it on the other side, so prints keep landing
   where LEGO puts them, also where they differ left and right.

The result keeps, per triangle, its side (-1 master, 1 other, 0 off the zone) and its
mirror partner, so a print can later be written as a half drawn twice.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

TOL = 0.5        # LDU a vertex may be off its partner's mirror image
FORCE_TOL = 1.0  # ... in triangles the user put in the zone by hand


@dataclass
class Mirrored:
    tris: np.ndarray     # (m, 3, 3) the symmetric mesh
    uvs: np.ndarray      # (m, 3, 2)
    side: np.ndarray     # (m,) -1 master half, 1 the other half (mirror images), 0 off the zone
    partner: np.ndarray  # (m,) the mirror image's index, -1 off the zone
    source: np.ndarray   # (m,) the original triangle it is (or lies on), for overrides
    plane: float         # LDraw x of the middle
    master: int          # -1: the master half is x < plane, 1: x > plane
    zone: np.ndarray     # (n,) original triangles in the zone

    @property
    def share(self) -> float:
        """The zone's share of the area."""
        a = _area(self.tris)
        return float(a[self.side != 0].sum() / a.sum()) if a.sum() else 0.0


def _area(tris: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2


def plane(tris: np.ndarray) -> float:
    """The middle: x = 0 or the middle of the bounds, whichever more vertices mirror onto."""
    from scipy.spatial import cKDTree
    v = np.unique(tris.reshape(-1, 3).round(4), axis=0)
    tree = cKDTree(v)
    best = None
    for c in (0.0, float(v[:, 0].min() + v[:, 0].max()) / 2):
        m = v.copy()
        m[:, 0] = 2 * c - m[:, 0]
        hit = float(np.mean(tree.query(m)[0] < 0.05))
        if best is None or hit > best[0] + 1e-9:
            best = (hit, c)
    return round(best[1], 4)


def _weld(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = tris.reshape(-1, 3)
    v, inv = np.unique(flat.round(4), axis=0, return_inverse=True)
    pos = np.zeros_like(v)
    np.add.at(pos, inv.ravel(), flat)
    cnt = np.bincount(inv.ravel(), minlength=len(v))[:, None]
    return pos / cnt, inv.reshape(-1, 3)


def _edges(F: np.ndarray, sel: np.ndarray | None = None) -> dict:
    """{(a, b) sorted: triangles}, of the selected triangles only when sel is given."""
    out: dict = {}
    for i, (a, b, c) in enumerate(F):
        if sel is not None and not sel[i]:
            continue
        for e in ((a, b), (b, c), (c, a)):
            out.setdefault((min(e), max(e)), []).append(i)
    return out


def _overlap_groups(W: np.ndarray, F: np.ndarray, partner: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Group number per triangle: a triangle and the triangles its mirror image overlaps are one group."""
    from shapely.geometry import Polygon
    n = len(F)
    up = list(range(n))

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    at: dict = {}
    for i, f in enumerate(F):
        for v in f:
            at.setdefault(int(v), []).append(i)
    for i in np.flatnonzero(good):
        m = W[partner[F[i]]]  # the mirror image's corners (snapped: exactly the mirror image)
        e1, e2 = m[1] - m[0], m[2] - m[0]
        nrm = np.cross(e1, e2)
        if np.linalg.norm(nrm) < 1e-9:
            continue
        u = e1 / np.linalg.norm(e1)
        w = np.cross(nrm / np.linalg.norm(nrm), u)
        flat = lambda p: [((q - m[0]) @ u, (q - m[0]) @ w) for q in p]
        pm = Polygon(flat(m)).buffer(0)
        for j in {t for v in partner[F[i]] for t in at.get(int(v), [])}:
            if find(i) == find(j):
                continue
            pj = Polygon(flat(W[F[j]])).buffer(0)
            if pm.intersection(pj).area > 1e-6 * max(pm.area, 1e-9):
                up[find(j)] = find(i)
    return np.array([find(i) for i in range(n)])


def _uv_on(p: np.ndarray, tri: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """UV of p on tri's plane (barycentric, extended past its edges)."""
    e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
    G = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
    try:
        b, c = np.linalg.solve(G, [(p - tri[0]) @ e1, (p - tri[0]) @ e2])
    except np.linalg.LinAlgError:
        return uv.mean(0)
    return uv[0] + b * (uv[1] - uv[0]) + c * (uv[2] - uv[0])


_CACHE: dict = {}


def symmetrize(tris: np.ndarray, uvs: np.ndarray, c: float | None = None, tol: float = TOL,
               keep=(), force=(), force_tol: float = FORCE_TOL, master: int = -1) -> Mirrored:
    """The mesh made symmetric where it nearly is (see the module doc). keep / force:
    original triangle numbers to leave out of the zone / to put in with force_tol."""
    tris, uvs = np.asarray(tris, float), np.asarray(uvs, float)
    key = hashlib.sha1(tris.tobytes() + uvs.tobytes() + json.dumps(
        [c, tol, sorted(map(int, keep)), sorted(map(int, force)), force_tol, master]).encode()).hexdigest()
    if key in _CACHE:
        return _CACHE[key]
    if len(_CACHE) > 32:
        _CACHE.clear()
    out = _symmetrize(tris, uvs, plane(tris) if c is None else float(c), tol, set(map(int, keep)),
                      set(map(int, force)), force_tol, master)
    _CACHE[key] = out
    return out


def _symmetrize(tris, uvs, c, tol, keep, force, force_tol, master) -> Mirrored:
    from scipy.spatial import cKDTree
    from .lego_parts import _closest
    n = len(tris)
    V, F = _weld(tris)
    nv = len(V)
    # 1. partners
    all_edges = _edges(F)
    fixed = np.zeros(nv, bool)  # on an open border: another object meets it there
    for (a, b), ts in all_edges.items():
        if len(ts) == 1:
            fixed[[a, b]] = True
    for i in keep:
        if 0 <= i < n:
            fixed[F[i]] = True
    mir = V.copy()
    mir[:, 0] = 2 * c - mir[:, 0]
    tree = cKDTree(V)
    d, j = tree.query(mir)
    partner = np.where((d < tol) & ~fixed, j, -1)
    mutual = partner >= 0
    mutual[mutual] = partner[partner[mutual]] == np.flatnonzero(mutual)
    partner[~mutual] = -1
    side_v = np.sign(np.round((V[:, 0] - c) * master, 6))  # +1: master side
    kept = [i for i in keep if 0 <= i < n]
    forced = {i for i in force if 0 <= i < n} - set(kept)
    # a forced triangle's corners take the vertex nearest their mirror image within force_tol as
    # partner (both ways, whatever that vertex picked itself); the triangles on the other side its
    # mirror image overlaps are forced too (a quad split along the other diagonal), until none is new
    for _ in range(8):
        for v in sorted({int(v) for i in forced for v in F[i]}, key=lambda v: d[v]):
            w = int(j[v])
            if partner[v] < 0 and d[v] < force_tol and not fixed[v] and not fixed[w] and partner[w] < 0:
                partner[v], partner[w] = w, v
        # 2. snap the other side onto the master side's mirror image
        W = V.copy()
        on = partner >= 0
        mid = on & (partner == np.arange(nv))
        W[mid, 0] = c
        other = on & ~mid & (side_v < 0)
        W[other, 0] = 2 * c - V[partner[other], 0]
        W[other, 1:] = V[partner[other], 1:]
        # 3. the zone: groups of triangles linked by overlapping each other's mirror images, each
        # taken whole when every corner in it has a partner (a quad split along the other diagonal
        # on the other side is one group of four); then any group at a border edge whose mirror
        # image is not a border edge goes too
        good = (partner[F] >= 0).all(1)
        good[kept] = False
        group = _overlap_groups(W, F, partner, good)
        grow = set(np.flatnonzero(np.isin(group, group[list(forced)]) & ~good).tolist()) - forced - set(kept) \
            if forced else set()
        if not grow:
            break
        forced |= grow
    zone = np.zeros(n, bool)
    for g in set(group.tolist()):
        mine = group == g
        zone[mine] = good[mine].all()
    open_ = {e for e, ts in all_edges.items() if len(ts) == 1}
    for _ in range(100):
        border = {e: ts for e, ts in _edges(F, zone).items() if len(ts) == 1}
        bad = set()
        for (a, b), ts in border.items():
            m = (min(partner[a], partner[b]), max(partner[a], partner[b]))
            if m not in border and not ((a, b) in open_ and m in open_):
                bad |= {group[t] for t in ts}
        if not bad:
            break
        zone[np.isin(group, list(bad))] = False
    # 4. rebuild the zone: its master-side part, cut at the middle, and that part mirrored
    snapped = W[F]
    keep_out = [i for i in range(n) if not zone[i]]
    pieces, piece_uv, piece_src = [], [], []
    cut: dict = {}

    def at_middle(a, b, i, ka, kb):
        """The point where edge a-b (corners ka, kb of triangle i) meets the middle, and its UV."""
        key = (min(F[i][ka], F[i][kb]), max(F[i][ka], F[i][kb]))
        pa, pb = snapped[i][ka], snapped[i][kb]
        t = (c - pa[0]) / (pb[0] - pa[0])
        if key not in cut:
            p = pa + t * (pb - pa)
            p[0] = c
            cut[key] = p
        return cut[key], uvs[i][ka] + t * (uvs[i][kb] - uvs[i][ka])

    for i in np.flatnonzero(zone):
        s = np.round((snapped[i][:, 0] - c) * master, 6)  # > 0 master side
        if (s >= 0).all():
            pieces.append(snapped[i]); piece_uv.append(uvs[i]); piece_src.append(i)
            continue
        if (s <= 0).all():
            continue  # the other side: replaced by the mirror image
        poly, puv = [], []
        for k in range(3):
            k2 = (k + 1) % 3
            if s[k] >= 0:
                poly.append(snapped[i][k]); puv.append(uvs[i][k])
            if (s[k] > 0 and s[k2] < 0) or (s[k] < 0 and s[k2] > 0):
                p, u = at_middle(snapped[i][k], snapped[i][k2], i, k, k2)
                poly.append(p); puv.append(u)
        for k in range(1, len(poly) - 1):
            pieces.append(np.array([poly[0], poly[k], poly[k + 1]]))
            piece_uv.append(np.array([puv[0], puv[k], puv[k + 1]])); piece_src.append(i)
    pieces = np.array(pieces).reshape(-1, 3, 3)
    piece_uv = np.array(piece_uv).reshape(-1, 3, 2)
    flat_mid = np.abs(pieces[:, :, 0] - c).max(1) < 1e-6 if len(pieces) else np.zeros(0, bool)
    halves = pieces[~flat_mid]
    mirrored = halves[:, ::-1].copy()  # mirroring turns the winding: reverse it back
    mirrored[:, :, 0] = 2 * c - mirrored[:, :, 0]
    # each mirrored piece is mapped like LEGO's triangle under it on the other side
    other_tris = [i for i in np.flatnonzero(zone) if not (np.round((snapped[i][:, 0] - c) * master, 6) >= 0).all()]
    m_uv = np.zeros((len(mirrored), 3, 2))
    m_src = np.full(len(mirrored), -1)
    if len(mirrored) and other_tris:
        cen = mirrored.mean(1)
        _, k = _closest(cen, snapped[other_tris])
        for q in range(len(mirrored)):
            src = other_tris[k[q]]
            m_uv[q] = [_uv_on(p, snapped[src], uvs[src]) for p in mirrored[q]]
            m_src[q] = src
    rest = np.array(keep_out, int)
    out_tris = np.concatenate([snapped[rest].reshape(-1, 3, 3), pieces[flat_mid], halves, mirrored])
    out_uvs = np.concatenate([uvs[rest].reshape(-1, 3, 2), piece_uv[flat_mid], piece_uv[~flat_mid], m_uv])
    nr, nf, nh = len(rest), int(flat_mid.sum()), len(halves)
    side = np.concatenate([np.zeros(nr, int), np.zeros(nf, int), -np.ones(nh, int), np.ones(nh, int)])
    partner_t = np.concatenate([np.full(nr, -1), np.arange(nr, nr + nf),
                                np.arange(nh) + nr + nf + nh, np.arange(nh) + nr + nf])
    source = np.concatenate([rest, np.array(piece_src, int)[flat_mid], np.array(piece_src, int)[~flat_mid], m_src])
    return Mirrored(out_tris, out_uvs, side, partner_t.astype(int), source.astype(int), c, master, zone)


def map_px(tris: np.ndarray, uvs: np.ndarray, c: float, points, size: tuple[int, int],
           place=None) -> tuple[np.ndarray, np.ndarray]:
    """(texture px, side) of texture px points carried across the middle x = c: each point onto
    the mesh through the UV triangle holding it (the nearest, when none), mirrored, and back
    to texture px through the UVs of the triangle it lands on. So a print area anywhere in the
    texture maps onto its mirror image's, wherever that is laid out. place: the print's
    placement [x, y, s, sy] (pipeline.place_pattern), undone first and done again after, as
    the UVs hold the artwork unplaced. side: -1 / 1, which side of the middle each point is on."""
    from .lego_parts import _closest
    W, H = size
    pts = np.asarray(points, float).reshape(-1, 2)
    px, py, s, sy = (list(place or []) + [0, 0, 100, None])[:4]
    scale = np.array([s, s if sy is None else sy], float) / 100
    mid, shift = np.array([W / 2, H / 2]), np.array([px / 100 * W, py / 100 * H])
    pts = (pts - mid - shift) / scale + mid
    T = np.stack([uvs[..., 0] * W, (1 - uvs[..., 1]) * H], -1)
    e0, e1 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    den = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    live = np.abs(den) > 1e-9
    safe = np.where(live, den, 1)
    p3 = np.zeros((len(pts), 3))
    for s0 in range(0, len(pts), 256):
        d = pts[s0:s0 + 256, None, :] - T[None, :, 0]
        b = np.where(live, (d[..., 0] * e1[:, 1] - d[..., 1] * e1[:, 0]) / safe, 9)
        cc = np.where(live, (e0[:, 0] * d[..., 1] - e0[:, 1] * d[..., 0]) / safe, 9)
        a = 1 - b - cc
        k = np.minimum(np.minimum(a, b), cc).argmax(1)
        r = np.arange(len(k))
        p3[s0:s0 + 256] = a[r, k, None] * tris[k, 0] + b[r, k, None] * tris[k, 1] + cc[r, k, None] * tris[k, 2]
    side = np.where(p3[:, 0] < c, -1, 1)
    q3 = p3.copy()
    q3[:, 0] = 2 * c - q3[:, 0]
    out = np.zeros((len(pts), 2))
    if len(q3):
        _, k = _closest(q3, tris)
        for j, (q, i) in enumerate(zip(q3, k)):
            u, v = _uv_on(q, tris[i], uvs[i])
            out[j] = (np.array([u * W, (1 - v) * H]) - mid) * scale + mid + shift
    return out, side
