"""Unrolled layouts: a print laid out again, one flat piece per printed area of the part.

LEGO's UV maps cut a curved part into many small islands (a minidoll's boot is spread
over a dozen), so in the texture a print's outlines break at every seam, and a point
dragged on the part in 3D jumps from island to island. An unrolled layout flattens each
connected printed area of the part in one piece (LSCM, then evened out with ARAP), cut
open where it has to be: a tube (a boot) once down the back, unless the user drew cuts
of their own on the part. The print is baked into a new image ("atlas") in that layout,
and the part's surface gets cells in it, so converting, editing the vectors (in 2D and
on the part in 3D) and saving all work on it as on any other texture.

The layout is made from the surface the print would convert on anyway (its cells, each
triangulated), so everything the cells know (their parent, patch, which way they face)
carries over. Triangles away from the print keep their own cells, scaled small into a
strip below the pieces: they stay part colour, as before.

Both layouts share their triangles, so a point moves from one to the other exactly: the
same triangle, the same barycentric weights (carry_points; Mirror on the part goes through
the print's own layout so). The Vectors view's edits are kept per layout instead: outlines
along the texture's empty parts or across the gaps between islands have no place on the
part to go to.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np
import shapely
from PIL import Image
from shapely.geometry import Polygon

from . import config
from .surfaces import Cell, Surface

VERSION = 5
MAX_SIZE = 2048   # the atlas's longest side, px
MARGIN = 6        # px between pieces in the atlas
DENSITY = 1.15    # atlas px per LDU against the print's finest (its 90th percentile): no detail lost
PAD_PX = 6        # px of print continued past each piece's edges (bleed), so edges don't fade
STRIP = 0.18      # the share of the atlas's height the unprinted triangles get
SPECK = 0.01      # a printed patch under this share of the print's area is a speck: left out
MAX_REACH = 60.0  # LDU: the most a piece may take in of the part past its print (layout's reach)
PATCH_CONE = 45.0   # degrees: a patch's faces point within this of the patch's own direction (layout's patches,
PATCH_CONES = (25.0, 65.0)  # unless told otherwise, within these: wider is fewer patches, each squeezed more at its rim)
PATCH_MOST = 20.0   # ... and no face of a patch, however it came into it, points this much further off than that
PATCH_LIMIT = 85.0  # nor past this: a face seen nearly edge-on has no room for its print
PATCH_SLIVER = 0.02 # LDU2: a triangle under this is a sliver, which goes where its neighbours go
PATCH_WELD = 1      # decimals of LDU: corners this near are one, when finding which triangles are neighbours
PATCH_SMALL = 0.004 # a patch under this share of its area's surface, or under PATCH_TRIS triangles, joins a neighbour
PATCH_TRIS = 6
REACH_CREASE = 30.0  # degrees: a piece does not grow across an edge of the part sharper than this

_cache: OrderedDict = OrderedDict()
_lock = threading.Lock()


def cache_dir() -> str:
    return os.path.join(os.path.dirname(config.config_path()), "unroll")


SOUND_COVER = 0.9     # Layout.sound: the least share of the print in the pieces
SOUND_STRETCH = 0.5   # ... and the least a piece's triangles keep of their area (its 10th percentile)


@dataclass
class Layout:
    key: str
    image: str                 # the baked atlas (PNG)
    surface: Surface           # cells in atlas px
    tris: np.ndarray           # (n, 3, 3) LDraw, each corner order as its cell writes faces
    old_px: np.ndarray         # (n, 3, 2) where each triangle is in the print's own texture px
    new_px: np.ndarray         # (n, 3, 2) and in the atlas
    pieces: list[dict]         # per piece: {"tris": n, "cuts": [[[x, y, z], ...]], "stretch": area ratio p10}
    kept: int                  # printed areas left in the print's own layout (could not be unrolled)
    specks: int = 0            # printed specks left out (paint on a few stray triangles)
    # Mirror print: per mirrored piece {"T": [a, b, c, d, e, f] (atlas px of the kept piece -> where
    # its copy shows it: x' = a x + c y + e, y' = b x + d y + f), "rings": the kept piece's outline}
    copies: list = field(default_factory=list)
    covered: float = 1.0       # share of the printed area (on the part) that lies in the pieces

    @property
    def sound(self) -> bool:
        """Whether the layout holds the print well enough to be chosen without asking: nearly all
        of it in pieces that lie flat without much squeezing, nothing left in its old layout."""
        return (not self.kept and self.covered >= SOUND_COVER
                and all(p["stretch"] >= SOUND_STRETCH for p in self.pieces))

    def info(self) -> dict:
        return {"key": self.key, "image": f"unroll:{self.key}.png", "pieces": len(self.pieces),
                "cuts": [c for p in self.pieces for c in p["cuts"]], "kept": self.kept, "specks": self.specks,
                "size": list(self.surface.tex_size), "copies": self.copies, "sound": self.sound}


# --- the surface as triangles -------------------------------------------------------------

def _triangulate(poly: np.ndarray) -> list[np.ndarray]:
    """A simple polygon's triangles (its own corners only)."""
    if len(poly) == 3:
        return [poly]
    g = Polygon(poly)
    if not g.is_valid or g.area < 1e-9:
        g = g.buffer(0)
        if g.is_empty:
            return []
    out = []
    for t in shapely.constrained_delaunay_triangles(g).geoms:
        out.append(np.asarray(t.exterior.coords[:3], float))
    return out


def _shoelace(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def surface_triangles(surface: Surface) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(tris (n, 3, 3) LDraw, px (n, 3, 2), cell index (n,)) of every cell, each triangle in the
    order faces are written in (a flipped cell's px order reversed), as autoparts' cells come."""
    T, P, C = [], [], []
    for ci, c in enumerate(surface.cells):
        for poly, A in (c.pieces or [(c.poly, c.affine)]):
            A = np.asarray(A, float)
            for q in _triangulate(np.asarray(poly, float)):
                # the order fit_original's triangles have: a flipped cell's px wind positive
                if (_shoelace(q) > 0) != bool(c.flip):
                    q = q[::-1]
                T.append(np.c_[q, np.ones(3)] @ A.T); P.append(q); C.append(ci)
    if not T:
        return np.zeros((0, 3, 3)), np.zeros((0, 3, 2)), np.zeros(0, int)
    return np.array(T), np.array(P), np.array(C)


def _conform(tris: np.ndarray, px: np.ndarray, cell: np.ndarray, tol: float = 2e-3):
    """The triangles with every corner of one that lies inside another's edge made a corner of that
    one too (it is split there): a mesh whose facets were subdivided has corners in the middle of
    a neighbour's edge, and laid flat such a corner would land off that edge, the two no longer
    meeting along it. The new corner's px is where it is on that triangle's own edge.
    -> (tris, px, cell)."""
    from scipy.spatial import cKDTree
    pts = np.unique(np.round(tris.reshape(-1, 3), 3), axis=0)
    kd = cKDTree(pts)
    T, P, C = [], [], []
    todo = [(t, q, int(c)) for t, q, c in zip(tris, px, cell)]
    while todo:
        t, q, c = todo.pop()
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            d = b - a
            L = float(np.linalg.norm(d))
            if L < 1e-9:
                continue
            best = None
            for j in kd.query_ball_point((a + b) / 2, L / 2):
                w = pts[j]
                u = float((w - a) @ d) / (L * L)
                if 0.02 < u < 0.98 and np.linalg.norm(a + u * d - w) < tol and (best is None or abs(u - 0.5) < abs(best[0] - 0.5)):
                    best = (u, w)
            if best is not None:
                u, w = best
                m = q[k] + u * (q[(k + 1) % 3] - q[k])
                o, qo = t[(k + 2) % 3], q[(k + 2) % 3]
                todo.append((np.array([a, w, o]), np.array([q[k], m, qo]), c))
                todo.append((np.array([w, b, o]), np.array([m, q[(k + 1) % 3], qo]), c))
                break
        else:
            T.append(t); P.append(q); C.append(c)
    return np.array(T), np.array(P), np.array(C)


def _weld(tris: np.ndarray, dec: int = 3) -> tuple[np.ndarray, np.ndarray]:
    k = np.round(tris.reshape(-1, 3), dec)
    pts, inv = np.unique(k, axis=0, return_inverse=True)
    return pts, inv.reshape(-1, 3)


def _edges(vi: np.ndarray, faces) -> dict:
    E: dict = {}
    for f in faces:
        a, b, c = vi[f]
        for e in ((a, b), (b, c), (c, a)):
            E.setdefault((min(e), max(e)), []).append(int(f))
    return E


def _sample(img: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Bilinear RGBA (premultiplied) at texture px (pixel centres at +0.5), edges clamped."""
    h, w = img.shape[:2]
    x = np.clip(px[..., 0] - 0.5, 0, w - 1.001)
    y = np.clip(px[..., 1] - 0.5, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _premul(rgba: np.ndarray) -> np.ndarray:
    out = rgba.astype(np.float32) / 255
    out[..., :3] *= out[..., 3:4]
    return out


# --- which triangles carry the print --------------------------------------------------------

def _printed(img: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Per triangle: does any of it carry print (alpha), sampled at its corners, middle and more."""
    w = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6],
                  [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])
    pts = np.einsum("kj,njd->nkd", w, px)
    return (_sample(img, pts)[..., 3] > 0.05).any(1)


def _finest(tris: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Per triangle: texture px per LDU along the direction the texture is finest in (the larger
    singular value of the map from the triangle's plane to the texture)."""
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    u = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    n = np.cross(e1, e2)
    v = np.cross(n, u)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    P = np.stack([np.c_[(e1 * u).sum(1), (e2 * u).sum(1)], np.c_[(e1 * v).sum(1), (e2 * v).sum(1)]], 1)
    D = np.stack([px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]], 2)
    ok = np.abs(np.linalg.det(P)) > 1e-12
    out = np.zeros(len(tris))
    if ok.any():
        J = D[ok] @ np.linalg.inv(P[ok])
        out[ok] = np.linalg.svd(J, compute_uv=False)[:, 0]
    return out


def _components(vi: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    E = _edges(vi, faces)
    par = {int(f): int(f) for f in faces}

    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for fs in E.values():
        for g in fs[1:]:
            a, b = fd(fs[0]), fd(g)
            if a != b:
                par[a] = b
    groups: dict = {}
    for f in faces:
        groups.setdefault(fd(int(f)), []).append(int(f))
    return [np.array(sorted(g)) for g in sorted(groups.values(), key=len, reverse=True)]


def _uv_islands(vi: np.ndarray, px: np.ndarray, faces: np.ndarray) -> int:
    """How many texture islands the faces lie on: neighbours in 3D that meet in the texture too."""
    E = _edges(vi, faces)
    par = {int(f): int(f) for f in faces}

    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def at(f, v):
        return tuple(np.round(px[f][list(vi[f]).index(v)], 2))
    for (a, b), fs in E.items():
        for g in fs[1:]:
            f = fs[0]
            if at(f, a) == at(g, a) and at(f, b) == at(g, b):
                x, y = fd(f), fd(g)
                if x != y:
                    par[x] = y
    return len({fd(int(f)) for f in faces})


def suggest(image_path: str, surface: Surface) -> dict | None:
    """{"islands": n, "areas": m} when the print is spread over many more texture islands than it has
    areas on the part (the boots' laces over a dozen), so unrolling it would help; else None."""
    if not surface.cells:
        return None
    with Image.open(image_path) as im:
        img = _premul(np.asarray(im.convert("RGBA")))
    s = surface.scaled(img.shape[1], img.shape[0]) if surface.tex_size != (img.shape[1], img.shape[0]) else surface
    tris, px, _ = surface_triangles(s)
    if not len(tris):
        return None
    _, vi = _weld(tris)
    pr = np.flatnonzero(_printed(img, px))
    if len(pr) < 8:
        return None
    areas = len(_components(vi, pr))
    islands = _uv_islands(vi, px, pr)
    return {"islands": islands, "areas": areas} if islands >= areas + 3 else None


# --- cutting a piece open ------------------------------------------------------------------

def _boundary_loops(vi: np.ndarray, faces: np.ndarray, cut: set) -> tuple[int, list[set], int]:
    """(chi, boundary loops as sets of welded vertices, corner count) of the faces cut open along cut."""
    E = _edges(vi, faces)
    idx = {int(f): i for i, f in enumerate(faces)}
    par = list(range(3 * len(faces)))

    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    bnd = []
    for e, fs in E.items():
        if len(fs) == 2 and e not in cut:
            f, g = fs
            for v in e:
                a = fd(3 * idx[f] + list(vi[f]).index(v))
                b = fd(3 * idx[g] + list(vi[g]).index(v))
                if a != b:
                    par[a] = b
        else:
            bnd.append((e, fs))
    corner = {}
    for i, f in enumerate(faces):
        for k in range(3):
            corner.setdefault(fd(3 * i + k), int(vi[f][k]))
    V = len(corner)
    nE = sum(len(fs) if (len(fs) == 2 and e in cut) else 1 for e, fs in E.items())
    chi = V - nE + len(faces)
    # loops: boundary edges joined at their split vertices
    adj: dict = {}
    for (a, b), fs in bnd:
        for f in fs[:2]:
            i = idx[f]
            ka, kb = fd(3 * i + list(vi[f]).index(a)), fd(3 * i + list(vi[f]).index(b))
            adj.setdefault(ka, set()).add(kb); adj.setdefault(kb, set()).add(ka)
    seen, loops = set(), []
    for s in adj:
        if s in seen:
            continue
        st, L = [s], set()
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x); L.add(corner[x]); st += list(adj[x])
        loops.append(L)
    return chi, loops, V


def _edge_cost(pts: np.ndarray, vi, faces, E, img, px, lo_z: float, hi_z: float) -> dict:
    """What cutting along each inner edge costs: its length, more where the print changes along or
    across it (an outline cut in two shows), and more towards the front (-z)."""
    cost = {}
    span = max(hi_z - lo_z, 1e-6)
    for e, fs in E.items():
        if len(fs) != 2:
            continue
        a, b = e
        f = fs[0]
        ia, ib = list(vi[f]).index(a), list(vi[f]).index(b)
        q = px[f][[ia, ib]]
        # the print along the edge against the middle of its triangle: an outline crossing it shows
        s = _sample(img, np.array([q[0], (q[0] + q[1]) / 2, q[1], px[f].mean(0)]))
        detail = float(np.abs(s[:3] - s[3]).max())
        L = float(np.linalg.norm(pts[a] - pts[b]))
        front = 1 - ((pts[a, 2] + pts[b, 2]) / 2 - lo_z) / span
        cost[e] = L * (1 + 12 * detail + 4 * front * front)
    return cost


def _path(G: dict, starts: set, goals: set) -> list[tuple[int, int]]:
    dist = {v: 0.0 for v in starts}
    prev: dict = {}
    h = [(0.0, v) for v in starts]
    heapq.heapify(h)
    end = None
    while h:
        d, x = heapq.heappop(h)
        if d > dist.get(x, np.inf):
            continue
        if x in goals:
            end = x
            break
        for y, w in G.get(x, ()):
            if d + w < dist.get(y, np.inf):
                dist[y] = d + w
                prev[y] = x
                heapq.heappush(h, (d + w, y))
    if end is None:
        return []
    out = []
    while end in prev:
        out.append((min(end, prev[end]), max(end, prev[end])))
        end = prev[end]
    return out


def _snap_cut(line: np.ndarray, pts: np.ndarray, used: np.ndarray, G: dict, reach: float = 3.0) -> list:
    """A drawn cut (LDraw points) as mesh edges: each point to the nearest vertex of the piece (within
    reach LDU), consecutive ones joined along the shortest way."""
    vs = []
    for p in line:
        d = np.linalg.norm(pts[used] - p, axis=1)
        k = int(np.argmin(d))
        if d[k] <= reach and (not vs or vs[-1] != used[k]):
            vs.append(int(used[k]))
    out = []
    plain = {v: [(y, np.linalg.norm(pts[v] - pts[y])) for y, _ in ws] for v, ws in G.items()}
    for a, b in zip(vs, vs[1:]):
        out += _path(plain, {a}, {b})
    return out


def _to_rims(es: list, rims: list[set], G: dict) -> list:
    """A drawn cut carried on to the piece's edges: each end not on one goes the cheapest way to
    the nearest edge, the second end to another edge than the first when the piece has more (a
    boot: top and sole), so a cut drawn part of the way still opens the piece there, alone."""
    if not rims:
        return []
    deg: dict = {}
    for a, b in es:
        deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
    ends = [v for v, n in deg.items() if n == 1][:2]
    out, reached = [], set()
    for v in ends:
        here = next((i for i, r in enumerate(rims) if v in r), None)
        if here is not None:
            reached.add(here)
            continue
        goals = [i for i in range(len(rims)) if i not in reached] or list(range(len(rims)))
        way = _path(G, {v}, set().union(*(rims[i] for i in goals)))
        if way:
            out += way
            last = {x for e in way for x in e}
            reached |= {i for i in goals if rims[i] & last}
    return out


def _cut_open(vi, faces, pts, img, px, user_cuts: list[np.ndarray]) -> tuple[set, list] | None:
    """The edges to cut so the piece lies flat as one disc: the user's cuts on it, then the cheapest
    ways joining every boundary loop to the first (a closed piece: one between its far ends).
    None when it can't be made a disc (a handle: genus > 0)."""
    E = _edges(vi, faces)
    used = np.unique(vi[faces])
    zs = pts[used, 2]
    cost = _edge_cost(pts, vi, faces, E, img, px, float(zs.min()), float(zs.max()))
    G: dict = {}
    for (a, b), w in cost.items():
        G.setdefault(a, []).append((b, w)); G.setdefault(b, []).append((a, w))
    cut: set = set()
    drawn = []
    rims = _boundary_loops(vi, faces, set())[1] if user_cuts else []
    for line in user_cuts:
        es = [e for e in _snap_cut(np.asarray(line, float), pts, used, G) if e in cost]
        if es:
            es += _to_rims(es, rims, G)
            cut |= set(es)
            drawn.append(es)
    for _ in range(8):
        chi, loops, _ = _boundary_loops(vi, faces, cut)
        if chi == 1 and len(loops) == 1:
            return cut, drawn
        if not loops:  # closed: open it between two far vertices
            a = int(used[0])
            b = int(used[np.argmax(np.linalg.norm(pts[used] - pts[a], axis=1))])
            es = _path(G, {a}, {b})
        else:
            rest = set().union(*loops[1:]) if len(loops) > 1 else set()
            if not rest:  # one loop but not a disc: a handle
                return None
            Gc = {v: [(y, w) for y, w in ws if (min(v, y), max(v, y)) not in cut] for v, ws in G.items()}
            es = _path(Gc, loops[0], rest)
        if not es:
            return None
        cut |= set(es)
        drawn.append(es)
    return None


# --- flattening -----------------------------------------------------------------------------

def _split_corners(vi, faces, cut) -> tuple[np.ndarray, int]:
    """Per face corner, its vertex of the cut-open piece."""
    E = _edges(vi, faces)
    idx = {int(f): i for i, f in enumerate(faces)}
    par = list(range(3 * len(faces)))

    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for e, fs in E.items():
        if len(fs) != 2 or e in cut:
            continue
        f, g = fs
        for v in e:
            a, b = fd(3 * idx[f] + list(vi[f]).index(v)), fd(3 * idx[g] + list(vi[g]).index(v))
            if a != b:
                par[a] = b
    roots: dict = {}
    cid = np.zeros((len(faces), 3), int)
    for i in range(len(faces)):
        for k in range(3):
            cid[i, k] = roots.setdefault(fd(3 * i + k), len(roots))
    return cid, len(roots)


def _local_frames(T: np.ndarray) -> np.ndarray:
    """Each triangle in its own plane, isometric: (n, 3, 2), first corner at 0, first edge along x."""
    e1 = T[:, 1] - T[:, 0]
    e2 = T[:, 2] - T[:, 0]
    x = e1 / (np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12)
    n = np.cross(e1, e2)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    y = np.cross(n, x)
    q = np.zeros((len(T), 3, 2))
    q[:, 1, 0] = (e1 * x).sum(1)
    q[:, 2, 0] = (e2 * x).sum(1)
    q[:, 2, 1] = (e2 * y).sum(1)
    return q


def _lscm(Q: np.ndarray, cid: np.ndarray, nv: int) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    n = len(Q)
    area = 0.5 * np.abs(Q[:, 1, 0] * Q[:, 2, 1] - Q[:, 2, 0] * Q[:, 1, 1])
    # a sliver weighs nothing: its huge weight would fold the piece round it
    s = np.where(area > 1e-6 * max(float(np.median(area)), 1e-12), 1 / np.sqrt(np.maximum(2 * area, 1e-12)), 0.0)
    W = np.stack([Q[:, 2] - Q[:, 1], Q[:, 0] - Q[:, 2], Q[:, 1] - Q[:, 0]], 1)  # (n, 3, 2)
    r, c, v = [], [], []
    for k in range(3):
        j = cid[:, k]
        wr, wi = W[:, k, 0] * s, W[:, k, 1] * s
        t = np.arange(n)
        r += [2 * t, 2 * t, 2 * t + 1, 2 * t + 1]
        c += [j, nv + j, j, nv + j]
        v += [wr, -wi, wi, wr]
    A = coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(2 * n, 2 * nv)).tocsc()
    # pin the two corners farthest apart in 3D-ish (in the first triangle's frame, by graph reach)
    a = int(cid[0, 0])
    b = int(cid[np.argmax(np.linalg.norm(Q[:, 0] - Q[0, 0], axis=1)) if n > 1 else 0, 1])
    if a == b:
        b = int(cid[0, 1])
    pins = {a: (0.0, 0.0), b: (1.0, 0.0)}
    keep = np.array([i for i in range(2 * nv) if i % nv not in pins])
    rhs = np.zeros(2 * n)
    for j, (u, w) in pins.items():
        rhs -= A[:, j].toarray().ravel() * u + A[:, nv + j].toarray().ravel() * w
    sol = lsqr(A[:, keep], rhs, atol=1e-10, btol=1e-10, iter_lim=50000)[0]
    full = np.zeros(2 * nv)
    full[keep] = sol
    for j, (u, w) in pins.items():
        full[j], full[nv + j] = u, w
    return np.stack([full[:nv], full[nv:]], 1)


def _arap(Q: np.ndarray, cid: np.ndarray, nv: int, uv: np.ndarray, live: np.ndarray, iters: int = 12) -> np.ndarray:
    """As-rigid-as-possible: each triangle's shape kept as near its own as the piece allows (local
    rotations, then one global solve), starting from LSCM, which keeps angles but not sizes."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized
    n = len(Q)
    # cotangent weights per triangle edge (opposite corner k)
    cot = np.zeros((n, 3))
    for k in range(3):
        a, b = Q[:, (k + 1) % 3] - Q[:, k], Q[:, (k + 2) % 3] - Q[:, k]
        cr = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        cot[:, k] = (a * b).sum(1) / np.maximum(cr, 1e-12)
    cot = np.clip(cot, 1e-3, 1e2)
    area = np.abs(_signed(Q))
    cot[area <= 1e-6 * max(float(np.median(area)), 1e-12)] = 0.0  # a sliver has no shape to keep
    r, c, v = [], [], []
    for k in range(3):
        i, j = cid[:, (k + 1) % 3], cid[:, (k + 2) % 3]
        w = cot[:, k] / 2
        r += [i, j, i, j]; c += [i, j, j, i]; v += [w, w, -w, -w]
    L = coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(nv, nv)).tocsr()
    L = L.tolil()
    L[0, :] = 0
    L[0, 0] = 1
    solve = factorized(L.tocsc())
    cur = uv.copy()
    for _ in range(iters):
        P = cur[cid]  # (n, 3, 2)
        # best rotation per triangle: Q -> P
        S = np.zeros((n, 2, 2))
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            dq = Q[:, i] - Q[:, j]
            dp = P[:, i] - P[:, j]
            S += cot[:, k, None, None] * dq[:, :, None] * dp[:, None, :]
        U, _, Vt = np.linalg.svd(S)
        R = np.einsum("nij,njk->nki", U, Vt)  # (U Vt)^T
        d = np.linalg.det(R)
        if (d < 0).any():
            U[d < 0, :, 1] *= -1
            R = np.einsum("nij,njk->nki", U, Vt)
        b = np.zeros((nv, 2))
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            e = np.einsum("nab,nb->na", R, Q[:, i] - Q[:, j]) * (cot[:, k, None] / 2)
            np.add.at(b, cid[:, i], e)
            np.add.at(b, cid[:, j], -e)
        b[0] = cur[0]
        nxt = np.stack([solve(b[:, 0]), solve(b[:, 1])], 1)
        if not np.isfinite(nxt).all():
            break
        # the whole step, or as much of it as turns no triangle over
        t = 1.0
        while t > 1 / 64 and _folds((cur + t * (nxt - cur))[cid], live):
            t /= 2
        if t <= 1 / 64:
            break
        cur = cur + t * (nxt - cur)
    return cur


def _flatten(T: np.ndarray, cid: np.ndarray, nv: int, real: int | None = None) -> np.ndarray | None:
    """(n, 3, 2) LDU, the piece laid flat, or None when it folds over. Triangles from real on
    are patches over holes: they may fold, they are dropped after."""
    Q = _local_frames(T)
    area = np.abs(_signed(Q))
    live = area > 1e-6 * max(float(np.median(area)), 1e-12)
    live[len(T) if real is None else real:] = False
    uv = _lscm(Q, cid, nv)
    P = uv[cid]
    # scale LSCM to the piece's own size (it is pinned at unit length)
    a3 = 0.5 * np.abs(Q[:, 1, 0] * Q[:, 2, 1] - Q[:, 2, 0] * Q[:, 1, 1]).sum()
    a2 = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])).sum()
    uv *= np.sqrt(a3 / max(a2, 1e-12))
    if not np.isfinite(uv).all() or _folds(uv[cid], live):
        return None
    uv = _arap(Q, cid, nv, uv, live)
    return uv[cid]


def _folds(P: np.ndarray, live: np.ndarray) -> bool:
    """Does any live triangle (one with area on the part, not a patch) wind against the rest:
    the flat piece folded over."""
    s = _signed(P)[live]
    return bool((np.sign(s) != np.sign(np.median(s))).any())


def _signed(P: np.ndarray) -> np.ndarray:
    return 0.5 * ((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))


def _orient(flat: np.ndarray, T: np.ndarray, old: np.ndarray) -> np.ndarray:
    """The flat piece turned so it reads as the print does: not mirrored against the print's own
    texture (most of its triangles wind the same way there), and the part's down (+y) down."""
    s_new, s_old = np.sign(_signed(flat)), np.sign(_signed(old))
    if (s_new == s_old).sum() < (s_new != s_old).sum():
        flat = flat * np.array([-1.0, 1.0])
    # the gradient of LDraw y over the flat piece, weighted by area: which way is down
    g = np.zeros(2)
    for P, t in zip(flat, T):
        M = np.array([P[1] - P[0], P[2] - P[0]])
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        dy = np.array([t[1, 1] - t[0, 1], t[2, 1] - t[0, 1]])
        g += np.linalg.solve(M, dy) * abs(np.linalg.det(M))
    if np.linalg.norm(g) > 1e-9:
        ang = np.arctan2(g[1], g[0]) - np.pi / 2  # turn g onto +y (px down)
        c, s = np.cos(-ang), np.sin(-ang)
        flat = flat @ np.array([[c, s], [-s, c]])
    return flat


# --- packing and baking ---------------------------------------------------------------------

def _pack(sizes: list[tuple[float, float]], margin: float) -> tuple[list[tuple[float, float]], float, float]:
    """Shelf packing: (x, y) per box, total width and height."""
    total = sum((w + margin) * (h + margin) for w, h in sizes)
    width = max(max(w for w, _ in sizes) + 2 * margin, np.sqrt(total) * 1.25)
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
    pos = [(0.0, 0.0)] * len(sizes)
    x, y, row = margin, margin, 0.0
    for i in order:
        w, h = sizes[i]
        if x + w + margin > width and x > margin:
            x, y, row = margin, y + row + margin, 0.0
        pos[i] = (x, y)
        x += w + margin
        row = max(row, h)
    return pos, width, y + row + margin


def _bake(img: np.ndarray, old: np.ndarray, new: np.ndarray, W: int, H: int) -> np.ndarray:
    """The atlas: each px of a piece's triangles sampled from the print where that point is in it,
    continued PAD_PX past the pieces' edges."""
    import cv2
    idx = np.full((H, W), -1, np.int32)
    for i, q in enumerate(new):
        cv2.fillPoly(idx, [np.round(q * 16).astype(np.int32)], int(i), lineType=cv2.LINE_8, shift=4)
    ys, xs = np.nonzero(idx >= 0)
    from scipy.ndimage import distance_transform_edt
    d, (iy, ix) = distance_transform_edt(idx < 0, return_indices=True)
    near = (idx < 0) & (d <= PAD_PX)
    ny, nx = np.nonzero(near)
    py = np.r_[ys, ny]
    pxx = np.r_[xs, nx]
    tri = np.r_[idx[ys, xs], idx[iy[ny, nx], ix[ny, nx]]]
    P = np.c_[pxx + 0.5, py + 0.5]
    A, B, C = new[tri, 0], new[tri, 1], new[tri, 2]
    v0, v1, v2 = B - A, C - A, P - A
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    b0 = 1 - b1 - b2
    src = old[tri, 0] * b0[:, None] + old[tri, 1] * b1[:, None] + old[tri, 2] * b2[:, None]
    out = np.zeros((H, W, 4), np.float32)
    out[py, pxx] = _sample(img, src)
    a = out[..., 3:4]
    out[..., :3] = np.where(a > 1e-6, out[..., :3] / np.maximum(a, 1e-6), 0)
    return np.clip(np.round(out * 255), 0, 255).astype(np.uint8)


# --- the layout -----------------------------------------------------------------------------

NO_PLACE = (0.0, 0.0, 100.0, 100.0)


def _placed(img: np.ndarray, px: np.ndarray, place) -> tuple[np.ndarray, np.ndarray]:
    """The print moved and scaled on the part the way Move and Scale do it (pipeline.place_pattern),
    as where to sample it: (image, px) for _sample. Past a side the print was moved or shrunk away
    from, the image is transparent (part colour), like the texture's own layout; elsewhere its
    edge carries on as before."""
    ox, oy, sx, sy = (float(v) for v in place)
    if (ox, oy, sx, sy) == NO_PLACE:
        return img, px
    from .pipeline import uncovered_sides
    h, w = img.shape[:2]
    s, t = sx / 100.0, sy / 100.0
    x0, y0 = (1 - s) * w / 2 + ox / 100 * w, (1 - t) * h / 2 + oy / 100 * h
    n = 2
    big = np.pad(img, ((n, n), (n, n), (0, 0)), mode="edge")
    gl, gt, gr, gb = uncovered_sides(w, h, ox, oy, sx, sy)
    if gl: big[:, :n] = 0
    if gr: big[:, -n:] = 0
    if gt: big[:n] = 0
    if gb: big[-n:] = 0
    return big, (px - [x0, y0]) / [s, t] + n


def _upscaled(img: np.ndarray, how: str) -> tuple[np.ndarray, float]:
    """The print (premultiplied RGBA) larger through the upscaler `how` names (upscale.py: "fast"
    or "learned"): its colours from that, its alpha resized smoothly. -> (image, how many times)."""
    from . import upscale
    a = img[..., 3:4]
    straight = np.where(a > 1e-6, img[..., :3] / np.maximum(a, 1e-6), 0)
    big = upscale.rgba(np.clip(np.round(np.concatenate([straight, a], 2) * 255), 0, 255).astype(np.uint8), how)
    return _premul(big), big.shape[1] / img.shape[1]


def _key(image_path: str, surface: Surface, cuts, place=NO_PLACE, upscale: str = "", mirror: int = 0,
         reach: float = 0.0, patches: float = 0.0) -> str:
    h = hashlib.sha1(f"v{VERSION}|{os.path.abspath(image_path)}|{os.path.getmtime(image_path)}".encode())
    if patches:
        h.update(f"|patches {patches} {PATCH_MOST} {PATCH_LIMIT} {PATCH_SMALL} {PATCH_TRIS}".encode())
    if reach:
        h.update(f"|reach {round(float(reach), 3)}".encode())
    if mirror:
        h.update(f"|mirror {int(mirror)}".encode())
    if upscale:
        h.update(f"|upscale {upscale}".encode())
    if tuple(float(v) for v in place) != NO_PLACE:
        h.update(repr(tuple(round(float(v), 4) for v in place)).encode())
    for c in surface.cells:
        c.fingerprint(h)
    h.update(repr(surface.tex_size).encode())
    h.update(json.dumps([np.round(np.asarray(c, float), 3).tolist() for c in cuts or []]).encode())
    return h.hexdigest()[:20]


def layout(image_path: str, surface: Surface, cuts=(), place=NO_PLACE, upscale: str = "",
           mirror: int = 0, reach: float = 0.0, patches: float | bool = False) -> Layout | None:
    """The print's unrolled layout on the surface (as surface_for gives it, any texture size), with
    the user's drawn cuts (LDraw polylines) and the print where Move and Scale put it on the part
    (place: Options.placement()), upscale: made from the print through that upscaler (Options.upscale:
    "fast" or "learned"), at as many times the density; None when nothing on it can be unrolled.
    mirror: -1 / 1, the side of the part's middle (LDraw x = 0) whose print is kept (Mirror print):
    the other side is then laid out and painted as that side's mirror image (_mirror_pieces).
    reach: LDU of the part past the print that each piece takes in besides (0: one ring of
    triangles), so an outline can be moved onto the part beyond where LEGO printed it.
    patches: True, or the angle in degrees a patch's faces may point off it (PATCH_CONE, kept
    within PATCH_CONES): each printed area cut into patches by the way its faces point (_patches_of), each laid
    flat on its own, seen straight on (_straight): for a print all over a rounded part (a marbled wig), which no one piece holds."""
    if not surface.cells:
        return None
    reach = min(max(float(reach or 0.0), 0.0), MAX_REACH)
    patches = patch_cone(patches)
    key = _key(image_path, surface, cuts, place, upscale, mirror, reach, patches)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    lay = _make(image_path, surface, [np.asarray(c, float) for c in cuts or []], key, place, upscale,
                int(mirror or 0), reach, patches)
    with _lock:
        _cache[key] = lay
        while len(_cache) > 6:
            _cache.popitem(last=False)
    return lay


def _reached(grow: np.ndarray, printed: np.ndarray, tris: np.ndarray, pts: np.ndarray, vi: np.ndarray,
             E: dict, reach: float) -> np.ndarray:
    """grow with the triangles within reach LDU of the print (their middle, from its nearest
    printed corner), each printed area growing on its own, ring by ring, through triangles as
    near: the part round that area. Two areas never grow into each other (a triangle next to
    another area's is left out), and none grows round a sharp edge of the part (REACH_CREASE: a
    boot's sole, the inside of a leg), so each stays a piece of its own that can be laid flat."""
    from scipy.spatial import cKDTree
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    smooth = np.cos(np.radians(REACH_CREASE))
    near = cKDTree(pts[np.unique(vi[printed])]).query(tris.mean(1))[0] <= reach
    owner = np.full(len(tris), -1)
    for i, comp in enumerate(_components(vi, np.flatnonzero(grow))):
        owner[comp] = i
    nb: dict = {}
    for fs in E.values():
        for f in fs:
            nb.setdefault(int(f), set()).update(int(g) for g in fs if g != f)
    front = [int(f) for f in np.flatnonzero(owner >= 0)]
    while front:
        nxt = []
        for f in front:
            for g in nb.get(f, ()):
                if owner[g] >= 0 or not near[g] or abs(float(n[f] @ n[g])) < smooth:
                    continue
                if any(owner[h] >= 0 and owner[h] != owner[f] for h in nb.get(g, ())):
                    continue  # it would join two areas
                owner[g] = owner[f]
                nxt.append(g)
        front = nxt
    return owner >= 0


def patch_cone(patches) -> float:
    """layout's patches as the angle it means: 0 for none, PATCH_CONE for True, else the angle
    asked for, within PATCH_CONES."""
    if patches is True:
        return PATCH_CONE
    try:
        v = float(patches or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return min(max(v, PATCH_CONES[0]), PATCH_CONES[1]) if v > 0 else 0.0


def _patches_of(vi: np.ndarray, comp: np.ndarray, tris: np.ndarray, a3: np.ndarray,
                cone: float = PATCH_CONE) -> list[np.ndarray]:
    """One printed area (its triangles) cut into patches that can each lie flat: grown from the
    largest triangle not yet in one, over shared corners, the triangle pointing most like the patch
    first, as long as it points within cone degrees of the patch's own direction (the mean of its
    faces, by area). Patches too small to be worth a piece (PATCH_SMALL, PATCH_TRIS) then join
    the neighbour they touch most."""
    import heapq
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    # neighbours: over a shared corner, not only a shared edge. A part's own mesh, cut where its
    # faces meet mid-edge, has many triangles with no whole edge in common with the one beside them
    at: dict = {}
    for f in comp:
        for v in vi[f]:
            at.setdefault(int(v), []).append(int(f))
    nb: dict = {int(f): sorted({g for v in vi[f] for g in at[int(v)]} - {int(f)}) for f in comp}
    owner: dict = {}
    cos_cone, count = float(np.cos(np.radians(cone))), 0
    for seed in comp[np.argsort(-a3[comp], kind="stable")]:
        seed = int(seed)
        if seed in owner:
            continue
        owner[seed], axis = count, n[seed] * a3[seed]
        heap = [(0.0, g) for g in nb[seed]]
        heapq.heapify(heap)
        while heap:
            _, g = heapq.heappop(heap)
            if g in owner:
                continue
            a = axis / max(float(np.linalg.norm(axis)), 1e-12)
            if float(n[g] @ a) < cos_cone:
                continue
            owner[g] = count
            axis = axis + n[g] * a3[g]
            for h in nb[g]:
                if h not in owner:
                    heapq.heappush(heap, (1.0 - float(n[h] @ a), h))
        count += 1
    members: dict = {}
    for f, c in owner.items():
        members.setdefault(c, []).append(f)
    whole = float(a3[comp].sum())
    cos_most = float(np.cos(np.radians(min(cone + PATCH_MOST, PATCH_LIMIT))))

    def facing(fs) -> np.ndarray:
        a = (n[fs] * a3[fs][:, None]).sum(0)
        return a / max(float(np.linalg.norm(a)), 1e-12)

    for _ in range(4 * count):  # the small ones into their neighbours, smallest first
        small = [(float(a3[fs].sum()), c) for c, fs in members.items()
                 if len(fs) < PATCH_TRIS or a3[fs].sum() < PATCH_SMALL * whole]
        done = False
        for _, c in sorted(small):
            share: dict = {}
            for f in members[c]:
                for g in nb[f]:
                    if owner[g] != c:
                        share[owner[g]] = share.get(owner[g], 0) + 1
            if not share:
                continue
            to = max(share, key=lambda k: (share[k], -k))
            if min((float(n[f] @ facing(members[to])) for f in members[c] if a3[f] > PATCH_SLIVER), default=1.0) < cos_most:
                continue  # it faces another way than that neighbour: it stays a patch of its own
            for f in members[c]:
                owner[f] = to
            members[to] += members.pop(c)
            done = True
            break
        if not done:
            break
    out = []
    for _, fs in sorted(members.items()):  # a patch's direction moved as it grew: what it left behind goes
        fs = np.array(sorted(fs), int)
        off = (n[fs] @ facing(fs) < cos_most) & (a3[fs] > PATCH_SLIVER)  # a sliver's own direction says nothing
        out.append(fs[~off])
        out += [np.asarray(c, int) for c in _components(vi, fs[off])] if off.any() else []
    return [fs for fs in out if len(fs)]


def _straight(T: np.ndarray, area: np.ndarray) -> np.ndarray:
    """A patch's triangles (n, 3, 3) seen straight on: laid on the plane square to the way the
    patch faces (the mean of its faces' normals, by area), in LDU (n, 3, 2). Its faces all point
    within PATCH_LIMIT of that, so none is seen from behind;
    and one flat picture laid on the part from that side (a PLANAR texture) is this very map."""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    a = (n * area[:, None]).sum(0)
    a /= max(float(np.linalg.norm(a)), 1e-12)
    u = np.cross(a, [0.0, 1.0, 0.0] if abs(a[1]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return np.stack([T @ u, T @ v], axis=-1)


def _make(image_path: str, surface: Surface, cuts: list[np.ndarray], key: str, place=NO_PLACE,
          upscale: str = "", mirror: int = 0, reach: float = 0.0, patches: float = 0.0) -> Layout | None:
    with Image.open(image_path) as im:
        img = _premul(np.asarray(im.convert("RGBA")))
    h, w = img.shape[:2]
    s = surface.scaled(w, h) if surface.tex_size != (w, h) else surface
    tris, px, cell = surface_triangles(s)
    if not len(tris):
        return None
    tris, px, cell = _conform(tris, px, cell)
    up_f = 1.0
    if upscale:
        img, up_f = _upscaled(img, upscale)
    img, spx = _placed(img, px * up_f, place)  # px: where each triangle is in the texture; spx: in the print as placed
    pts, vi = _weld(tris)
    printed = _printed(img, spx)
    if not printed.any():
        return None
    # one ring more round the print, so its edges aren't the pieces' edges
    E = _edges(vi, np.arange(len(tris)))
    grow = printed.copy()
    for fs in E.values():
        if any(printed[f] for f in fs):
            grow[fs] = True
    if reach > 0:  # and as far past it as asked for
        grow = _reached(grow, printed, tris, pts, vi, E, reach)
    grow |= _holes(vi, grow)
    pieces, flats, kept = [], [], 0
    a3 = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2
    total = float(a3[printed].sum())
    speck, stay = np.zeros(len(tris), bool), np.zeros(len(tris), bool)  # stay: could not be laid flat
    todo = []
    if patches:  # all of it in patches, the corners joined loosely (PATCH_WELD) so a mesh with slits is one
        todo = [(c, True) for c in _patches_of(_weld(tris, PATCH_WELD)[1], np.flatnonzero(grow), tris, a3, patches)]
    for comp in [] if patches else _components(vi, np.flatnonzero(grow)):
        if a3[comp][printed[comp]].sum() < SPECK * total:  # paint on a few stray triangles: left out
            speck[comp] = True
            continue
        todo.append((comp, False))
    for comp, straight in todo:
        if straight:  # a patch: seen straight on, which holds whatever state its mesh is in
            flat = _orient(_straight(tris[comp], a3[comp]), tris[comp], px[comp])
            ratio = np.abs(_signed(flat)) / np.maximum(a3[comp], 1e-12)
            pieces.append({"faces": comp, "flat": flat, "cuts": [], "stretch": float(np.percentile(ratio, 10))})
            flats.append(flat)
            continue
        if len(comp) < 2:
            kept += 1
            stay[comp] = True
            continue
        mine = [c for c in cuts if len(c) >= 2 and np.linalg.norm(pts[np.unique(vi[comp])][:, None] - c[None], axis=2).min() <= 3.0]
        # the piece with its small holes patched for the flattening (patches dropped after)
        patch = _patches(vi, comp, pts)
        lvi = np.r_[vi[comp], patch].astype(int)
        ltris = pts[lvi]
        lpx = np.r_[spx[comp], np.repeat(spx[comp].mean((0, 1))[None, None], len(patch), 0).repeat(3, 1)]
        faces = np.arange(len(lvi))
        got = _cut_open(lvi, faces, pts, img, lpx, mine)
        if got is None:
            kept += 1
            stay[comp] = True
            continue
        cut, drawn = got
        cid, nv = _split_corners(lvi, faces, cut)
        flat = _flatten(ltris, cid, nv, len(comp))
        if flat is None:
            kept += 1
            stay[comp] = True
            continue
        flat = flat[:len(comp)]
        flat = _orient(flat, tris[comp], px[comp])
        ratio = np.abs(_signed(flat)) / np.maximum(a3[comp], 1e-12)
        lines = [_polyline(es, pts) for es in drawn]
        pieces.append({"faces": comp, "flat": flat, "cuts": [ln for ln in lines if len(ln) > 1],
                       "stretch": float(np.percentile(ratio, 10))})
        flats.append(flat)
    if not pieces:
        return None
    # the print's density (px per LDU) where it is finest, so the laces keep their detail; the
    # texture's (so Move and Scale don't move the pieces), along each triangle's finest direction
    # (a print squeezed one way keeps its detail that way too)
    dens = float(np.percentile(_finest(tris[printed], px[printed]), 90)) * DENSITY * up_f
    boxes = []
    for p in pieces:
        f = p["flat"].reshape(-1, 2)
        lo, hi = f.min(0), f.max(0)
        p["lo"] = lo
        boxes.append(((hi - lo)[0] * dens, (hi - lo)[1] * dens))
    pos, W, Hp = _pack(boxes, MARGIN)
    if mirror:  # Mirror print: the other side's pieces are the kept side's, mirrored
        pieces, pos, Hp = _mirror_pieces(pieces, pos, boxes, tris, mirror, W, Hp, dens)
    rest = np.ones(len(tris), bool)
    for p in pieces:
        rest[p["faces"]] = False
    strip_h = max(16.0, Hp * STRIP) if rest.any() else 0.0
    H = Hp + strip_h
    scale = min(1.0, MAX_SIZE / max(W, H))
    N_w, N_h = int(np.ceil(W * scale)), int(np.ceil(H * scale))
    new = np.zeros_like(px)
    for p, (x, y) in zip(pieces, pos):
        new[p["faces"]] = ((p["flat"] - p["lo"]) * dens * p.get("k", 1.0) + [x, y]) * scale
    if rest.any():  # the rest in its own layout, shrunk into the strip
        q = px[rest].reshape(-1, 2)
        lo, hi = q.min(0), q.max(0)
        k = min((W - 2 * MARGIN) / max(hi[0] - lo[0], 1e-6), (strip_h - 2 * MARGIN) / max(hi[1] - lo[1], 1e-6))
        new[rest] = ((px[rest] - lo) * k + [MARGIN, Hp + MARGIN]) * scale
    atlas = np.zeros((N_h, N_w, 4), np.uint8)
    on = ~rest | stay  # the pieces, and what could not be unrolled with its print, shrunk in the strip
    src, dst, copies = [spx[on]], [new[on]], []
    for p, (x, y) in zip(pieces, pos):
        if "of" in p:  # a mirrored piece: the kept piece's print, flipped onto it
            on[p["faces"]] = False
            src[0], dst[0] = spx[on], new[on]
            src.append(spx[p["of"]["faces"]])
            dst.append(((p["of"]["flat"] * [-1.0, 1.0] - p["lo"]) * dens * p["k"] + [x, y]) * scale)
            # the same as a transform of the atlas: the kept piece's px -> its copy's
            kx, ky = pos[next(i for i, o in enumerate(pieces) if o is p["of"])]
            lo, k = p["of"]["lo"], p["k"]
            T = [-k, 0.0, 0.0, k,
                 float(scale * ((kx / dens - lo[0] - p["lo"][0]) * dens * k + x)),
                 float(scale * ((-ky / dens + lo[1] - p["lo"][1]) * dens * k + y))]
            from shapely.geometry import Polygon
            from shapely.ops import unary_union
            u = unary_union([Polygon(t).buffer(0) for t in new[p["of"]["faces"]]]).buffer(1.5).simplify(0.3)
            copies.append({"T": [round(float(v), 4) for v in T],
                           "rings": [np.round(np.asarray(r.coords, float)[:-1], 1).tolist()
                                     for g in getattr(u, "geoms", [u]) if not g.is_empty for r in (g.exterior, *g.interiors)]})
    atlas[:] = _bake(img, np.concatenate(src), np.concatenate(dst), N_w, N_h)
    os.makedirs(cache_dir(), exist_ok=True)
    out = os.path.join(cache_dir(), f"{key}.png")
    Image.fromarray(atlas).save(out)
    surf = _cells(tris, new, cell, s, (N_w, N_h))
    return Layout(key, out, surf, tris, px, new,
                  [{"tris": int(len(p["faces"])), "cuts": p["cuts"], "stretch": round(p["stretch"], 3)} for p in pieces],
                  kept, int(len(_components(vi, np.flatnonzero(speck)))) if speck.any() else 0, copies,
                  float(a3[printed & ~rest].sum() / max(total, 1e-12)))


def _mirror_pieces(pieces: list[dict], pos: list, boxes: list, tris: np.ndarray, keep: int,
                   W: float, Hp: float, dens: float) -> tuple[list[dict], list, float]:
    """Mirror print: (pieces, their places, the packed height) with the pieces on the other side
    of the part's middle (LDraw x = 0) taken out, and for each piece on the kept side one more
    that is its mirror image: the triangles over there that lie on the kept piece's, mirrored,
    laid flat as the kept piece flipped. Each corner takes the flat place of the kept piece's
    corner it mirrors (the one on its own side of a cut), so the copy fits its triangles even
    where the two sides are split along another diagonal. The copy goes where the piece it
    replaces lay, made smaller ("k") when it does not fit there, so the atlas keeps its size and
    the kept pieces their places (outlines edited before stay where they are); with no piece to
    replace, on a new row under the others. A piece across the middle is left as it is."""
    from .lego_parts import _closest
    eps = 1e-3
    cx = tris[:, :, 0].mean(1)
    def side(p):
        x = cx[p["faces"]]
        return 1 if (x > eps).all() else -1 if (x < -eps).all() else 0
    sides = [side(p) for p in pieces]
    if keep not in sides:
        return pieces, pos, Hp
    taken = np.zeros(len(tris), bool)
    for p, sd in zip(pieces, sides):
        if sd != -keep:
            taken[p["faces"]] = True
    free = [i for i, sd in enumerate(sides) if sd == -keep]  # the places of the pieces taken out
    cand = np.flatnonzero(~taken & (cx * keep < -eps))
    out, out_pos = [], []
    for i, (p, sd) in enumerate(zip(pieces, sides)):
        if sd != -keep:
            out.append(p); out_pos.append(pos[i])
    mir = np.array([-1.0, 1.0, 1.0])
    for i, (p, sd) in enumerate(zip(pieces, sides)):
        if sd != keep or not len(cand):
            continue
        K, F = tris[p["faces"]], p["flat"]
        M = tris[cand] * mir  # the other side's triangles, brought over
        size = float(np.sqrt(np.linalg.norm(np.cross(K[:, 1] - K[:, 0], K[:, 2] - K[:, 0]), axis=1).mean()))
        d, k = _closest(M.mean(1), K)
        hit = d < 0.05 * max(size, 1e-6)
        if not hit.any():
            continue
        faces, M, k = cand[hit], M[hit], k[hit]
        cand = cand[~hit]
        # each corner where the kept triangle under it puts it, then onto the kept piece's own
        # corner there (nearest of its flat places: a corner on a cut has one per side)
        A, e1, e2 = K[k, 0], K[k, 1] - K[k, 0], K[k, 2] - K[k, 0]
        g11, g12, g22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        den = np.maximum(g11 * g22 - g12 * g12, 1e-18)
        at = {}
        for t, f in zip(K, F):
            for c in range(3):
                at.setdefault(tuple(np.round(t[c], 2)), []).append(f[c])
        flat = np.zeros((len(faces), 3, 2))
        for c in range(3):
            v = M[:, c] - A
            r1, r2 = (v * e1).sum(1), (v * e2).sum(1)
            b1, b2 = (r1 * g22 - r2 * g12) / den, (r2 * g11 - r1 * g12) / den
            est = F[k, 0] + b1[:, None] * (F[k, 1] - F[k, 0]) + b2[:, None] * (F[k, 2] - F[k, 0])
            for j in range(len(faces)):
                own = at.get(tuple(np.round(M[j, c], 2)))
                if own:
                    own = np.asarray(own)
                    est[j] = own[np.linalg.norm(own - est[j], axis=1).argmin()]
            flat[:, c] = est
        whole = (F * [-1.0, 1.0]).reshape(-1, 2)
        w, h = boxes[i]
        # the piece it replaces: the one with most of its triangles
        slot = max(free, key=lambda f: len(np.intersect1d(pieces[f]["faces"], faces)), default=None)
        k = 1.0
        if slot is not None:
            free.remove(slot)
            xy = pos[slot]
            k = min(1.0, boxes[slot][0] / max(w, 1e-9), boxes[slot][1] / max(h, 1e-9))
        else:  # a new row under the others
            xy = (float(MARGIN), Hp)
            Hp += h + MARGIN
        out.append({"faces": faces, "flat": flat * [-1.0, 1.0], "cuts": [], "stretch": p["stretch"],
                    "lo": whole.min(0), "of": p, "k": k})
        out_pos.append(xy)
    return out, out_pos, Hp


SMALL_LOOP = 0.2  # a hole in a piece whose rim is under this share of its longest rim gets patched


def _loop_order(es: list) -> list[int]:
    """Directed edges (a, b) of one loop as its vertices in order."""
    nxt = {a: b for a, b in es}
    start = es[0][0]
    out, v = [start], nxt.get(start)
    while v is not None and v != start and len(out) <= len(es):
        out.append(v)
        v = nxt.get(v)
    return out


def _patches(vi: np.ndarray, faces: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Triangles (welded vertex triples, wound as the piece's own) closing its small holes: a
    triangle the part's surface left out (a stretched bit kept plain) is a hole the flattening
    would otherwise have to cut to. Rims much shorter than the piece's longest stay holes no more."""
    E = _edges(vi, faces)
    directed = []
    for f in faces:
        a, b, c = vi[f]
        for x, y in ((a, b), (b, c), (c, a)):
            if len(E[(min(x, y), max(x, y))]) == 1:
                directed.append((int(y), int(x)))  # the hole goes round the other way
    if not directed:
        return np.zeros((0, 3), int)
    # split into loops
    by: dict = {}
    for e in directed:
        by.setdefault(e[0], []).append(e)
    loops, used = [], set()
    for e in directed:
        if e in used:
            continue
        loop, cur = [], e
        while cur is not None and cur not in used:
            used.add(cur); loop.append(cur)
            cur = next((x for x in by.get(cur[1], []) if x not in used), None)
        loops.append(loop)
    rim = [sum(np.linalg.norm(pts[a] - pts[b]) for a, b in lp) for lp in loops]
    longest = max(rim)
    out = []
    for lp, r in zip(loops, rim):
        if r >= SMALL_LOOP * longest or len(lp) < 3:
            continue
        vs = _loop_order(lp)
        out += [(vs[0], vs[k], vs[k + 1]) for k in range(1, len(vs) - 1)]
    return np.array(out, int).reshape(-1, 3)


HOLE_SHARE = 0.08 # an unprinted patch inside a piece joins it up to this share of its triangles


def _holes(vi: np.ndarray, grow: np.ndarray) -> np.ndarray:
    """Small unprinted patches with print all round them (a gap in the laces): each would be a
    boundary of its own and want a cut to it. Big ones (the bottom of a sole) stay out."""
    out = np.zeros_like(grow)
    comps = _components(vi, np.flatnonzero(grow))
    owner = np.full(len(grow), -1)
    for i, c in enumerate(comps):
        owner[c] = i
    E = _edges(vi, np.arange(len(grow)))
    for hole in _components(vi, np.flatnonzero(~grow)):
        hs = set(hole.tolist())
        touch, open_edge = set(), False
        for f in hole:
            a, b, c = vi[f]
            for e in ((a, b), (b, c), (c, a)):
                fs = E[(min(e), max(e))]
                if len(fs) == 1:
                    open_edge = True  # on the part's own edge: not enclosed
                touch |= {int(owner[g]) for g in fs if g not in hs and owner[g] >= 0}
        if open_edge or len(touch) != 1:
            continue
        piece = comps[touch.pop()]
        if len(hole) <= max(2, HOLE_SHARE * len(piece)):
            out[hole] = True
    return out


def _polyline(es: list, pts: np.ndarray) -> list:
    """The cut's edges as one line of LDraw points (they come as a path)."""
    if not es:
        return []
    adj: dict = {}
    for a, b in es:
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    ends = [v for v, n in adj.items() if len(n) == 1] or [es[0][0]]
    line, prev, cur = [ends[0]], None, ends[0]
    while True:
        nxt = [v for v in adj[cur] if v != prev and v not in line]
        if not nxt:
            break
        prev, cur = cur, nxt[0]
        line.append(cur)
    return np.round(pts[line], 3).tolist()


def _cells(tris: np.ndarray, new: np.ndarray, cell: np.ndarray, s: Surface, size) -> Surface:
    """The atlas's cells: the triangles merged again (as autoparts merges a mesh's), each group of one
    old cell's parent and patch, so what the cells knew still holds."""
    from .lego_parts import _merge_cells
    labels = [(s.cells[c].parent, s.cells[c].patch) for c in cell]
    kinds = sorted(set(labels))
    got = _merge_cells(list(tris), list(new), parents=[kinds.index(lb) for lb in labels])
    cells = []
    for c in got:
        parent, patch = kinds[c["parent"]]
        cells.append(Cell(np.array(c["poly"], float), np.array(c["affine"], float), bool(c["flip"]), parent, patch=patch))
    return Surface(s.name, cells, size, s.base_lines, "Unrolled layout", dict(s.extra))


# --- moving points between layouts ----------------------------------------------------------

def carry_points(points: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Points (texture px of the src layout) to the dst layout: each on its triangle (the nearest
    one when on none), with the same barycentric weights."""
    pts = np.asarray(points, float).reshape(-1, 2)
    if not len(pts):
        return pts
    A, B, C = src[:, 0], src[:, 1], src[:, 2]
    v0, v1 = B - A, C - A
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    out = np.zeros_like(pts)
    for i, p in enumerate(pts):
        v2 = p - A
        b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        b0 = 1 - b1 - b2
        miss = np.maximum(0, -np.minimum(np.minimum(b0, b1), b2))
        miss = np.where(ok, miss, np.inf)
        t = int(np.argmin(miss))
        w = np.array([b0[t], b1[t], b2[t]])
        if miss[t] > 0:  # off every triangle: onto the nearest one's edge
            w = np.clip(w, 0, None)
            w /= w.sum()
        out[i] = w @ dst[t]
    return out
