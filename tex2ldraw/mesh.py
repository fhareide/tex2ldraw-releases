"""Region polygons from shared chains, triangulation and quad merging."""
from __future__ import annotations

import dataclasses
import heapq
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon

from .boundary import OUTSIDE, Chain
from .simplify import simplify_chain


@dataclass
class MeshParams:
    tol: float = 1.0           # Douglas-Peucker tolerance, working pixels
    corner_k: int = 4          # corner detection window, lattice steps
    corner_angle: float = 125  # turns sharper than this (degrees) are corners
    smooth_iters: int = 4
    make_quads: bool = True
    refine: float = 0.0        # "beautify": angle bound (degrees) inner points aim for (_refine, _reduce); 0 = off
    refine_size: float = 2.0   # ... but triangles this small (circumradius, working px) are left as they are


def _ring_area(r: np.ndarray) -> float:
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(x[:-1] @ y[1:] - y[:-1] @ x[1:] + x[-1] * y[0] - y[-1] * x[0])


def _key(p) -> tuple[float, float]:
    return (float(p[0]), float(p[1]))


def _assemble(region: int, chains: list[Chain], simp: list[np.ndarray], idx: list[int]) -> list[np.ndarray]:
    pieces = []
    for ci in idx:
        c = chains[ci]
        pieces.append(simp[ci] if c.left == region else simp[ci][::-1])
    by_start: dict[tuple, list[int]] = {}
    for i, p in enumerate(pieces):
        by_start.setdefault(_key(p[0]), []).append(i)
    used = [False] * len(pieces)
    rings = []
    for i in range(len(pieces)):
        if used[i]:
            continue
        used[i] = True
        ring = [pieces[i]]
        start, end = _key(pieces[i][0]), _key(pieces[i][-1])
        while end != start:
            nxt = next((j for j in by_start.get(end, []) if not used[j]), None)
            if nxt is None:
                raise ValueError(f"region {region}: open ring")
            used[nxt] = True
            ring.append(pieces[nxt][1:])
            end = _key(pieces[nxt][-1])
        r = np.vstack(ring)[:-1]
        if len(r) >= 3:
            rings.append(r)
    return rings


def _polygon(rings: list[np.ndarray]) -> Polygon:
    if not rings:
        raise ValueError("outline collapsed")
    rings = sorted(rings, key=lambda r: -abs(_ring_area(r)))
    return Polygon(rings[0], rings[1:])


def _unpinched(rings: list[np.ndarray]):
    """The region from rings that touch themselves or each other only at single points
    (pinches), as one or more pieces joined there: Polygon or MultiPolygon. None when a
    loop has no area or the pieces still cross."""
    loops = []
    for r in rings:
        path, at = [], {}
        for p in r:
            k = _key(p)
            if k in at:  # back at a point already on the path: what is between closes a loop
                i = at[k]
                loops.append(np.array(path[i:]))
                for q in path[i + 1:]:
                    del at[_key(q)]
                del path[i + 1:]
            else:
                at[k] = len(path)
                path.append(p)
        loops.append(np.array(path))
    if any(len(lp) < 3 or abs(_ring_area(lp)) < 1e-9 for lp in loops):
        return None
    # Winding can't tell them apart (a pinched-off hole winds like the outline), nesting can:
    # a loop inside an odd number of others is a hole, of the smallest outline round it.
    polys = [Polygon(lp) for lp in loops]
    inside = [[j for j, o in enumerate(polys) if j != i and o.covers(p)] for i, p in enumerate(polys)]
    shells = [i for i in range(len(loops)) if len(inside[i]) % 2 == 0]
    holes: dict[int, list] = {i: [] for i in shells}
    for i in range(len(loops)):
        if len(inside[i]) % 2:
            around = [j for j in inside[i] if j in holes]
            holes[min(around, key=lambda j: polys[j].area)].append(loops[i])
    pieces = [Polygon(loops[i], holes[i]) for i in shells]
    g = pieces[0] if len(pieces) == 1 else shapely.MultiPolygon(pieces)
    return g if g.is_valid and g.area > 0 else None


def region_chains(labels: np.ndarray, chains: list[Chain]) -> list[list[int]]:
    """For each region, the chains on its outline."""
    by_region: list[list[int]] = [[] for _ in range(int(labels.max()) + 1)]
    for ci, c in enumerate(chains):
        for r in (c.left, c.right):
            if r != OUTSIDE:
                by_region[r].append(ci)
    return by_region


def _crossing_chains(idx: list[int], simp) -> set[int]:
    """The chains among idx whose simplified points cross themselves or another of them.

    Chains meet only at their end points (junctions); touching anywhere else is a crossing.
    """
    pts = [np.asarray(simp(ci), float) for ci in idx]
    lines = [shapely.LineString(p) if len(p) >= 2 else None for p in pts]
    ends = [{_key(p[0]), _key(p[-1])} for p in pts]
    out = set()
    for k, ln in enumerate(lines):
        if ln is not None and not ln.is_simple:
            out.add(idx[k])
    live = [k for k, ln in enumerate(lines) if ln is not None]
    if not live:
        return out
    tree = shapely.STRtree([lines[k] for k in live])
    for a_i, b_i in zip(*tree.query([lines[k] for k in live], predicate="intersects")):
        a, b = live[a_i], live[b_i]
        if a >= b:
            continue
        hit = lines[a].intersection(lines[b])
        shared = ends[a] & ends[b]
        if hit.geom_type not in ("Point", "MultiPoint") or any(
                _key(g.coords[0]) not in shared for g in getattr(hit, "geoms", [hit])):
            out |= {idx[a], idx[b]}
    return out


def build_polygons(labels: np.ndarray, chains: list[Chain], params: MeshParams, fits: dict | None = None,
                   out_chains: list | None = None):
    """Simplify chains and assemble one valid polygon per region.

    Regions whose simplified outline self-intersects, or that overlap a
    neighbour, get their chains re-simplified with progressively smaller
    tolerances, down to the raw pixel staircase, which is always valid. Only
    the chains that cross something go finer while any do, so one bad spot
    does not turn a whole region's outline back into pixel steps.
    fits (chain index -> prims.Fit, changed in place): closed chains drawn as
    a primitive's vertices instead; a region that comes out invalid drops
    its chains' fits first.
    out_chains, when given, gets each chain's final simplified points (the vectors).
    """
    n_regions = int(labels.max()) + 1
    by_region = region_chains(labels, chains)
    fits = {} if fits is None else fits

    level = np.zeros(len(chains), int)
    levels = [(1.0, 1.0), (0.5, 0.5), (0.25, 0.25), (0.25, 0.0), (0.1, 0.0), (0.0, 0.0)]  # (tolerance, smoothing) scales
    cache: dict[tuple[int, int], np.ndarray] = {}

    def simp(ci: int) -> np.ndarray:
        if ci in fits:
            return fits[ci].ring_points(chains[ci].points)
        key = (ci, int(level[ci]))
        if key not in cache:
            t, s = levels[level[ci]]
            c = chains[ci]
            cache[key] = simplify_chain(c.points, c.closed, tol=params.tol * t,
                                        corner_k=params.corner_k, corner_angle=params.corner_angle,
                                        smooth_iters=int(round(params.smooth_iters * s)))
        return cache[key]

    polys: list[Polygon | None] = [None] * n_regions
    dirty = set(range(n_regions))
    fallback = set()
    for _ in range(2 * len(levels) + 2):  # crossing chains go finer first, then whole regions
        simplified = {ci: simp(ci) for r in dirty for ci in by_region[r]}
        all_s = [simplified.get(ci) for ci in range(len(chains))]
        bad = set()
        for r in dirty:
            try:
                p = _polygon(_assemble(r, chains, all_s, by_region[r]))
                polys[r] = p if p.is_valid and p.area > 0 else None
            except ValueError:
                polys[r] = None
            if polys[r] is None:
                bad.add(r)
        # Neighbouring regions must not overlap after simplification.
        live = [i for i, p in enumerate(polys) if p is not None]
        tree = shapely.STRtree([polys[i] for i in live])
        for a_i, b_i in zip(*tree.query([polys[i] for i in live], predicate="overlaps")):
            a, b = live[a_i], live[b_i]
            if a < b and polys[a].intersection(polys[b]).area > 1e-6:
                bad |= {a, b}
        if not bad:
            break
        crossing = _crossing_chains(sorted({ci for r in bad for ci in by_region[r]}), simp)
        for r in bad:
            snapped = [ci for ci in by_region[r] if ci in fits]
            for ci in snapped:  # the primitive's vertices did not fit; try the outline again
                del fits[ci]
            if snapped:
                continue
            fallback.add(r)
            # Only the chains that cross something go finer; the rest of the outline
            # keeps its simplification (all of them when no crossing explains it).
            culprits = [ci for ci in by_region[r] if ci in crossing and level[ci] < len(levels) - 1]
            for ci in culprits or by_region[r]:
                level[ci] = min(level[ci] + 1, len(levels) - 1)
        # Recompute the bad regions and every region sharing their chains.
        dirty = {rr for r in bad for ci in by_region[r] for rr in (chains[ci].left, chains[ci].right) if rr != OUTSIDE}
    if out_chains is not None:
        out_chains += [simp(ci) for ci in range(len(chains))]
    return polys, len(fallback)


def polygons_from_vectors(chains: list[Chain], n_regions: int,
                          pinch: bool = False) -> tuple[list[Polygon | None], list[int]]:
    """One polygon per region from chains whose points are final (edited by hand): no
    simplifying and no retries. (polygons, regions that came out invalid or overlap a
    neighbour); those regions' polygons are None. pinch: a region whose outline touches
    itself at single points (say, a letter meeting the image edge at one point, with the
    background going round it) is fine, as pieces joined there (a MultiPolygon)."""
    by_region: list[list[int]] = [[] for _ in range(n_regions)]
    for ci, c in enumerate(chains):
        for r in (c.left, c.right):
            if r != OUTSIDE and 0 <= r < n_regions:
                by_region[r].append(ci)
    pts = [np.asarray(c.points, float) for c in chains]
    polys: list[Polygon | None] = [None] * n_regions
    bad = set()
    for r in range(n_regions):
        if not by_region[r]:
            continue
        try:
            rings = _assemble(r, chains, pts, by_region[r])
            p = _polygon(rings)
            polys[r] = p if p.is_valid and p.area > 0 else _unpinched(rings) if pinch else None
        except ValueError:
            polys[r] = None
        if polys[r] is None:
            bad.add(r)
    live = [i for i, p in enumerate(polys) if p is not None]
    if live:
        tree = shapely.STRtree([polys[i] for i in live])
        for a_i, b_i in zip(*tree.query([polys[i] for i in live], predicate="overlaps")):
            a, b = live[a_i], live[b_i]
            if a < b and polys[a].intersection(polys[b]).area > 1e-6:
                bad |= {a, b}
    for r in bad:
        polys[r] = None
    return polys, sorted(bad)


def region_majority(polys: list[Polygon | None], codes: np.ndarray, default: int = 16) -> np.ndarray:
    """Each polygon's most common code among the pixels whose centres it holds (codes: (H, W)).

    Hand-edited vectors keep their regions, not their colours: this colours them
    from the current colour rows, so a remap still applies."""
    out = np.full(len(polys), default, np.int32)
    H, W = codes.shape
    flat = codes.ravel()
    for r, p in enumerate(polys):
        if p is None:
            continue
        key = (p.wkb, H, W)
        with _region_lock:
            px = _pixel_cache.get(key)
            if px is not None:
                _pixel_cache.move_to_end(key)
        if px is None:
            px = _pixels(p, H, W)
            with _region_lock:
                _pixel_cache[key] = px
                while len(_pixel_cache) > 20000:
                    _pixel_cache.popitem(last=False)
        if not len(px):
            continue
        vals, counts = np.unique(flat[px], return_counts=True)
        out[r] = int(vals[counts.argmax()])
    return out


# region_majority's pixels per region outline (and image size), whatever the colours
_pixel_cache: OrderedDict = OrderedDict()


def _pixels(p: Polygon, H: int, W: int) -> np.ndarray:
    """Flat indices into an (H, W) image of the pixels whose centres p holds, else the one
    under its representative point; none when p lies off the image."""
    x0, y0, x1, y1 = p.bounds
    xs = np.arange(max(0, int(np.floor(x0))), min(W, int(np.ceil(x1)))) + 0.5
    ys = np.arange(max(0, int(np.floor(y0))), min(H, int(np.ceil(y1)))) + 0.5
    if not len(xs) or not len(ys):
        return np.zeros(0, np.intp)
    gx, gy = np.meshgrid(xs, ys)
    inside = shapely.contains_xy(p, gx, gy)
    if not inside.any():
        gx, gy = np.array([[p.representative_point().x]]), np.array([[p.representative_point().y]])
        inside = np.ones((1, 1), bool)
    return np.clip(gy[inside].astype(int), 0, H - 1) * W + np.clip(gx[inside].astype(int), 0, W - 1)


def _orient(pts: np.ndarray) -> np.ndarray:
    return pts if _ring_area(pts) > 0 else pts[::-1]


def _turns(q) -> tuple[list[float], list[float]]:
    """A small ring's (cross product at each corner's end of its edge, edge lengths), edge i
    running from point i to i + 1; plain floats, as numpy costs more than it saves at this size."""
    n = len(q)
    d = [(q[(i + 1) % n][0] - q[i][0], q[(i + 1) % n][1] - q[i][1]) for i in range(n)]
    cr = [d[i][0] * d[(i + 1) % n][1] - d[i][1] * d[(i + 1) % n][0] for i in range(n)]
    return cr, [math.sqrt(x * x + y * y) for x, y in d]


def _convex(q, eps: float = 1e-9) -> bool:
    cr, _ = _turns(q)
    return all(c > eps for c in cr) or all(c < -eps for c in cr)


def _merge_quads(tris: list[np.ndarray], min_sine: float = 0.0) -> list[np.ndarray]:
    """Greedily pair triangles that share an edge and form a convex quad (each corner's sine
    over min_sine: no corner lying on the straight line between its neighbours)."""
    edge_map: dict[tuple, list[int]] = {}
    keys = [[tuple(p) for p in tri.tolist()] for tri in tris]
    for t, k in enumerate(keys):
        for i in range(3):
            e = tuple(sorted((k[i], k[(i + 1) % 3])))
            edge_map.setdefault(e, []).append(t)
    cands = []
    for e, ts in edge_map.items():
        if len(ts) != 2:
            continue
        a, b = ts
        ka, kb = keys[a], keys[b]
        # Quad = triangle a with the opposite vertex of b inserted on edge e.
        ia = next(i for i in range(3) if tuple(sorted((ka[i], ka[(i + 1) % 3]))) == e)
        opp = next(p for p in kb if p not in e)
        q = (ka[ia], opp, ka[(ia + 1) % 3], ka[(ia + 2) % 3])
        cr, n = _turns(q)
        if not (all(c > 1e-9 for c in cr) or all(c < -1e-9 for c in cr)):  # _convex
            continue
        # Prefer squarish quads: score by the smallest corner sine.
        sine = min(abs(cr[i]) / ((n[i] + 1e-12) * (n[(i + 1) % 4] + 1e-12)) for i in range(4))
        if sine <= min_sine:
            continue
        cands.append((sine, a, b, q))
    mate = _match(len(tris), cands)
    out = [_orient(np.array(q)) for _, a, b, q in cands if mate[a] == b]
    out += [tris[i] for i in range(len(tris)) if mate[i] < 0]
    return out


def _match(n: int, cands: list[tuple]) -> list[int]:
    """Pair as many triangles as possible: each one's partner, or -1.

    Greedy first, the triangle with the fewest free partners taking its
    squarest one, then augmenting paths re-pair chains of triangles so a
    leftover one can join in.
    """
    adj: list[dict[int, float]] = [{} for _ in range(n)]
    for score, a, b, _ in cands:
        adj[a][b] = adj[b][a] = score
    mate = [-1] * n
    free = [len(adj[i]) for i in range(n)]
    heap = [(free[i], i) for i in range(n) if free[i]]
    heapq.heapify(heap)
    while heap:
        k, a = heapq.heappop(heap)
        if mate[a] >= 0 or k != free[a]:
            continue
        opts = [b for b in adj[a] if mate[b] < 0]
        if not opts:
            continue
        b = max(opts, key=lambda b: adj[a][b])
        mate[a], mate[b] = b, a
        for c in (a, b):
            for d in adj[c]:
                if mate[d] < 0:
                    free[d] -= 1
                    heapq.heappush(heap, (free[d], d))

    def augment(u: int, seen: set[int]) -> bool:
        # iterative DFS along free edge -> matched edge -> free edge ...
        stack = [(u, iter(adj[u]))]
        path = []
        while stack:
            v, it = stack[-1]
            w = next((w for w in it if w not in seen), None)
            if w is None:
                stack.pop()
                if path:
                    path.pop()
                continue
            seen.add(w)
            if mate[w] < 0 and w != u:
                pairs = path + [(v, w)]
                for x, y in pairs:
                    mate[x], mate[y] = y, x
                return True
            m = mate[w]
            if m >= 0 and m not in seen:
                seen.add(m)
                path.append((v, w))
                stack.append((m, iter(adj[m])))
        return False

    improved = True
    while improved:
        improved = False
        for u in range(n):
            if mate[u] < 0 and adj[u] and augment(u, {u}):
                improved = True
    return mate


def _triangulate_polygon(p: Polygon, refine: float = 0.0, refine_size: float = 2.0) -> list[np.ndarray]:
    t = shapely.get_coordinates(shapely.constrained_delaunay_triangles(p)).reshape(-1, 4, 2)[:, :3]
    area = 0.5 * ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
                  - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    tris = [x if a > 0 else x[::-1] for x, a in zip(t, area) if abs(a) > 1e-9]
    return _refine(p, tris, refine, refine_size) if refine > 0 and tris else tris


def _refine(poly: Polygon, tris: list[np.ndarray], min_angle: float, min_size: float) -> list[np.ndarray]:
    """Inner points for thin triangles (Chew / Ruppert style, Bowyer-Watson insertion).

    The constrained Delaunay triangulation is already the best one for the
    outline's own vertices, but a long outline with nothing inside (a disc)
    can only be split into fans of thin triangles. Each triangle with an
    angle under min_angle gets its circumcentre added, when that lies inside
    the polygon and off every outline edge's diametral circle; the outline is
    never touched, so neighbouring regions still share exactly their edge
    vertices. Triangles smaller than min_size (circumradius) are left as they are.
    _reduce then takes out every point that isn't needed.
    """
    pts: list[np.ndarray] = []
    index: dict[tuple, int] = {}

    def vid(p):
        k = _key(p)
        if k not in index:
            index[k] = len(pts)
            pts.append(np.asarray(p, float))
        return index[k]
    T = [[vid(p) for p in t] for t in tris]   # positive shoelace area, like _orient
    n_outline = len(pts)
    alive = [True] * len(T)
    edges: dict[tuple[int, int], list[int]] = {}

    def link(t):
        for i in range(3):
            a, b = T[t][i], T[t][(i + 1) % 3]
            edges.setdefault((min(a, b), max(a, b)), []).append(t)

    for t in range(len(T)):
        link(t)
    fixed = {e for e, ts in edges.items() if len(ts) == 1}  # the outline
    seg = np.array([[pts[a], pts[b]] for a, b in fixed])
    sin_min = np.sin(np.radians(min_angle))

    def circle(t):
        a, b, c = (pts[i] for i in T[t])
        d = 2 * ((a[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (a[1] - c[1]))
        if abs(d) < 1e-12:
            return None, np.inf
        a2, b2 = (a - c) @ (a - c), (b - c) @ (b - c)
        u = c + np.array([a2 * (b[1] - c[1]) - b2 * (a[1] - c[1]), b2 * (a[0] - c[0]) - a2 * (b[0] - c[0])]) / d
        return u, float(np.hypot(*(u - a)))

    def skinny(t):
        a, b, c = (pts[i] for i in T[t])
        ls = sorted(float(np.hypot(*v)) for v in (b - a, c - b, a - c))
        _, r = circle(t)
        # shortest edge / (2 R) is the sine of the smallest angle
        return r > min_size and ls[0] < 2 * r * sin_min

    budget = 4 * len(pts) + 16
    queue = [t for t in range(len(T)) if skinny(t)]
    tried = set()
    while queue and budget > 0:
        t = queue.pop()
        if not alive[t] or t in tried or not skinny(t):
            continue
        tried.add(t)
        c, _ = circle(t)
        if c is None or not shapely.contains_xy(poly, c[0], c[1]):
            continue
        if len(seg) and np.any(np.einsum("ij,ij->i", seg[:, 0] - c, seg[:, 1] - c) < 0):
            continue  # inside an outline edge's diametral circle: that edge can't be split
        # Bowyer-Watson cavity: triangles whose circumcircle holds c, joined across free edges.
        cav, stack = {t}, [t]
        while stack:
            u = stack.pop()
            for i in range(3):
                a, b = T[u][i], T[u][(i + 1) % 3]
                e = (min(a, b), max(a, b))
                if e in fixed:
                    continue
                for w in edges[e]:
                    if w != u and w not in cav and alive[w]:
                        cc, r = circle(w)
                        if cc is not None and np.hypot(*(c - cc)) < r * (1 - 1e-9):
                            cav.add(w)
                            stack.append(w)
        rim = []
        for u in cav:
            for i in range(3):
                a, b = T[u][i], T[u][(i + 1) % 3]
                if not any(w in cav for w in edges[(min(a, b), max(a, b))] if w != u):
                    rim.append((a, b))
        new = [(a, b) for a, b in rim]
        if any(_ring_area(np.array([pts[a], pts[b], c])) <= 1e-9 for a, b in new):
            continue  # c does not see the whole cavity: leave this triangle
        k = vid(c)
        for u in cav:
            alive[u] = False
            for i in range(3):
                a, b = T[u][i], T[u][(i + 1) % 3]
                edges[(min(a, b), max(a, b))].remove(u)
        for a, b in new:
            T.append([a, b, k]); alive.append(True)
            link(len(T) - 1)
            if skinny(len(T) - 1):
                queue.append(len(T) - 1)
        budget -= 1
    live = [T[t] for t in range(len(T)) if alive[t]]
    worst = min(_angle3(*(np.asarray(p) for p in t)) for t in tris)
    xy = [(float(p[0]), float(p[1])) for p in pts]
    live = _reduce(xy, live, n_outline, min(np.radians(min_angle), 1.8 * worst))
    return [np.array([xy[i] for i in t]) for t in live]


def _angle3(a, b, c) -> float:
    """Smallest angle of triangle abc, radians."""
    out = np.pi
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        u, v = q - p, r - p
        nu, nv = np.hypot(*u), np.hypot(*v)
        if nu == 0 or nv == 0:
            return 0.0
        out = min(out, float(np.arccos(np.clip(u @ v / (nu * nv), -1, 1))))
    return out


def _area3(a, b, c) -> float:
    return 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))


def _ang3(a, b, c) -> float:
    """Smallest angle of triangle abc (points as tuples), radians."""
    out = math.pi
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        ux, uy, vx, vy = q[0] - p[0], q[1] - p[1], r[0] - p[0], r[1] - p[1]
        nu, nv = math.hypot(ux, uy), math.hypot(vx, vy)
        if nu == 0 or nv == 0:
            return 0.0
        out = min(out, math.acos(max(-1.0, min(1.0, (ux * vx + uy * vy) / (nu * nv)))))
    return out


def _reduce(pts: list, tris: list[list[int]], n_fixed: int, keep: float) -> list[list[int]]:
    """Fewest inner points that still do their job ("Beautify").

    Refining to an angle bound fills a plain area with points that only add
    faces. Inner points (index n_fixed and up) are taken out again, several at
    a time and never two neighbours at once, best first, while the faces that
    fill each one's hole keep their smallest angle at `keep` or more. Between
    rounds the ones left move to the middle of their neighbours (Laplacian
    smoothing, as Blender's Smooth Vertices), where they serve best: a disc
    ends as a fan from its centre, like LDraw's 4-4disc.
    """
    tris = [list(t) for t in tris]
    alive = [True] * len(tris)
    at: dict[int, set[int]] = {}
    for i, t in enumerate(tris):
        for v in t:
            at.setdefault(v, set()).add(i)

    def ring(v):
        nxt = {}
        for i in at[v]:
            t = tris[i]
            k = t.index(v)
            nxt[t[(k + 1) % 3]] = t[(k + 2) % 3]
        if len(nxt) != len(at[v]):
            return None
        start = next(iter(nxt))
        out, a = [start], nxt[start]
        while a != start:
            if a not in nxt or len(out) > len(nxt):
                return None
            out.append(a)
            a = nxt[a]
        return out if len(out) == len(nxt) else None

    def fill(r):
        """Faces for the hole a point leaves (its neighbours' ring), or None."""
        poly = Polygon([pts[i] for i in r])
        if not poly.is_valid or poly.area <= 0:
            return None
        key = {_key(pts[i]): i for i in r}
        out = []
        for g in shapely.constrained_delaunay_triangles(poly).geoms:
            c = g.exterior.coords[:3]
            if any(_key(q) not in key for q in c):
                return None
            t = [key[_key(q)] for q in c]
            if _area3(*(pts[i] for i in t)) < 0:
                t = t[::-1]
            out.append(t)
        return out if len(out) == len(r) - 2 else None

    def centre(r):
        """Area centroid of the ring r (not the mean of its points: tracing spaces them unevenly)."""
        if r is None:
            return None
        a = cx = cy = 0.0
        for i, j in zip(r, r[1:] + r[:1]):
            (x0, y0), (x1, y1) = pts[i], pts[j]
            c = x0 * y1 - x1 * y0
            a += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c
        if abs(a) < 1e-12:
            return (sum(pts[i][0] for i in r) / len(r), sum(pts[i][1] for i in r) / len(r))
        return (cx / (3 * a), cy / (3 * a))

    def merged_ring(v, w, rv):
        """The ring around v and w together: v's ring with w replaced by w's ring."""
        rw = ring(w)
        if rw is None or w not in rv:
            return None
        k, j = rv.index(w), rw.index(v)
        return rv[:k] + rw[j + 1:] + rw[:j] + rv[k + 1:]

    def smooth(rounds=8):
        for _ in range(rounds):
            moved = False
            for v in list(at):
                if v < n_fixed or not at[v]:
                    continue
                r = ring(v)
                if r is None:
                    continue
                old = pts[v]
                new = centre(r)
                if abs(new[0] - old[0]) + abs(new[1] - old[1]) < 1e-6:
                    continue
                before = min(_ang3(*(pts[i] for i in tris[t])) for t in at[v])
                pts[v] = new
                after = [tris[t] for t in at[v]]
                if any(_area3(*(pts[i] for i in t)) <= 1e-9 for t in after) or \
                        min(_ang3(*(pts[i] for i in t)) for t in after) < before - 1e-9:
                    pts[v] = old
                else:
                    moved = True
            if not moved:
                break

    def collapse(v, w):
        """(faces, smallest angle, position) when inner points v and w merge into one (kept
        as w): in the middle of their neighbours, where smoothing would take it, or halfway."""
        both = at[v] & at[w]
        rv, rw = ring(v), ring(w)
        if len(both) != 2 or rv is None or rw is None or len(set(rv) & set(rw)) != 2:
            return None, None, None
        out = [[w if x == v else x for x in tris[i]] for i in (at[v] | at[w]) - both]
        best = (None, None, None)
        for m in (centre(merged_ring(v, w, rv)), ((pts[v][0] + pts[w][0]) / 2, (pts[v][1] + pts[w][1]) / 2)):
            if m is None:
                continue
            P = lambda x: m if x == w else pts[x]
            if any(_area3(*(P(x) for x in t)) <= 1e-9 for t in out):
                continue
            q = min(_ang3(*(P(x) for x in t)) for t in out)
            if best[1] is None or q > best[1]:
                best = (out, q, m)
        return best

    def apply(gone: set[int], new: list[list[int]]):
        for i in gone:
            alive[i] = False
            for x in tris[i]:
                at[x].discard(i)
        for t in new:
            tris.append(t); alive.append(True)
            for x in t:
                at.setdefault(x, set()).add(len(tris) - 1)

    while True:
        smooth()
        inner = [v for v in at if v >= n_fixed and at[v]]
        cands = []
        for v in inner:
            r = ring(v)
            f = fill(r) if r else None
            if f is not None:
                q = min(_ang3(*(pts[i] for i in t)) for t in f)
                if q >= keep:
                    cands.append((q, "drop", v, None, f))
            for w in {x for i in at[v] for x in tris[i]}:
                if w > v and w >= n_fixed:
                    f, q, m = collapse(v, w)
                    if f is not None and q >= keep:
                        cands.append((q, ("merge", m), v, w, f))
        if not cands:
            break
        blocked = set()
        for q, op, v, w, f in sorted(cands, key=lambda c: -c[0]):
            if v not in at or (w is not None and w not in at):
                continue
            touched = {x for u in (v, w) if u is not None for i in at[u] for x in tris[i]}
            if touched & blocked:
                continue
            blocked |= touched
            if op == "drop":
                apply(set(at[v]), f)
            else:
                pts[w] = op[1]
                apply(set(at[v] | at[w]), f)
            at.pop(v, None)
    return [t for i, t in enumerate(tris) if alive[i]]


def _pieces(g) -> list[Polygon]:
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon) and x.area > 1e-9]


def _flat_faces(q: Polygon, flat, quads: bool) -> list[np.ndarray] | None:
    """q's faces triangulated in flat (Surface.flat_maps) coordinates and taken back to px, or
    None when q does not come out as a valid polygon there."""
    ext = np.array(q.exterior.coords[:-1])
    rings = [ext] + [np.array(r.coords[:-1]) for r in q.interiors]
    to2 = [flat(r) for r in rings]
    g = Polygon(to2[0], to2[1:])
    if not g.is_valid or g.area <= 0:
        return None
    back = {tuple(p): x for r, r2 in zip(rings, to2) for p, x in zip(r2, r)}
    tris = _triangulate_polygon(g)
    if quads:  # a point on an LDraw edge is a 180 degree corner of the quad across it
        tris = _merge_quads(tris, min_sine=1e-3)
    out = []
    for t in tris:
        px = [back.get(tuple(p)) for p in t]
        if any(x is None for x in px):
            return None
        out.append(np.array(px))
    return out


def triangulate(polys: list[Polygon | None], region_codes: np.ndarray, params: MeshParams,
                cells: list[Polygon] | None = None, snap: float = 1e-6,
                owners: list[int] | None = None, flat: list | None = None) -> list[tuple]:
    """Faces in working-pixel coords with positive shoelace area.

    Without cells: (colour code, points). With cells (flat facets of a curved
    part, in working px): regions are cut along the cell borders first and
    each face is (colour code, points, cell index). owners, when given, gets
    each face's region index appended. flat (Surface.flat_maps): cells whose
    pieces are triangulated in their LDraw triangle's plane instead of in px.

    Each region's faces are kept (_region_cache) by everything they come from,
    so moving one point of an edited outline only triangulates the regions on
    either side of it again.
    """
    faces = []
    tree = shapely.STRtree(cells) if cells else None
    how = (dataclasses.astuple(params), snap)
    cell_keys: dict[int, bytes] = {}

    def cell_key(ci):  # a cell by its outline and, triangulated flat, where that lands in the plane
        if ci not in cell_keys:
            g = cells[ci]
            k = g.wkb
            if flat is not None and flat[ci] is not None:
                f = flat[ci]
                k += f.key if hasattr(f, "key") else np.asarray(f(shapely.get_coordinates(g)), float).tobytes()
            cell_keys[ci] = k
        return cell_keys[ci]
    for r, p in enumerate(polys):
        if p is None:
            continue
        code = int(region_codes[r])
        hits = None if cells is None else [int(ci) for ci in tree.query(p, predicate="intersects")]
        key = (p.wkb, how, None if hits is None else tuple((ci, cell_key(ci)) for ci in hits))
        with _region_lock:
            got = _region_cache.get(key)
            if got is not None:
                _region_cache.move_to_end(key)
        if got is None:
            got = _region_faces(p, params, cells, hits, flat, snap)
            with _region_lock:
                _region_cache[key] = got
                while len(_region_cache) > 20000:
                    _region_cache.popitem(last=False)
        faces += [(code, f.copy()) if ci is None else (code, f.copy(), ci) for f, ci in got]
        if owners is not None:
            owners += [r] * (len(faces) - len(owners))
    return faces


# triangulate's faces per region (without the colour, so a recolour finds them too): [(points, cell)]
_region_cache: OrderedDict = OrderedDict()
_region_lock = threading.Lock()


def _region_faces(p: Polygon, params: MeshParams, cells: list[Polygon] | None, hits: list[int] | None,
                  flat: list | None, snap: float) -> list[tuple[np.ndarray, int | None]]:
    if cells is None:
        tris = [t for q in _pieces(p) for t in _triangulate_polygon(q, params.refine, params.refine_size)]
        return [(f, None) for f in (_merge_quads(tris) if params.make_quads else tris)]
    out = []
    for ci in hits:
        for piece in _pieces(p.intersection(cells[ci])):
            # Snap so the cut points two neighbouring pieces compute
            # independently come out identical.
            piece = shapely.set_precision(piece, snap)
            if flat is not None and flat[ci] is not None:
                done = [_flat_faces(q, flat[ci], params.make_quads) for q in _pieces(piece)]
                if all(d is not None for d in done):
                    out += [(f, ci) for d in done for f in d]
                    continue
            tris = []
            for q in _pieces(piece):
                tris += _triangulate_polygon(q, params.refine, params.refine_size)
            if params.make_quads:
                tris = _merge_quads(tris)
            out += [(f, ci) for f in tris]
    return out
