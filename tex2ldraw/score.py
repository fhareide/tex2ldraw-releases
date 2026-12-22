"""Render faces back to pixels and check mesh integrity."""
from __future__ import annotations

import threading
from collections import Counter, OrderedDict

import numpy as np
import shapely
from PIL import Image, ImageDraw

from .colors import LDColor, srgb_to_lab


def render(faces, colors: dict[int, LDColor], work_w: int, work_h: int, out_w: int, out_h: int,
           main_rgb: tuple[int, int, int], supersample: int = 2) -> np.ndarray:
    W, H = out_w * supersample, out_h * supersample
    img = Image.new("RGB", (W, H), (255, 0, 255))
    dr = ImageDraw.Draw(img)
    sx, sy = W / work_w, H / work_h
    for f in faces:
        code, pts = f[0], f[1]
        rgb = main_rgb if code == 16 else colors[code].rgb
        dr.polygon([(float(x * sx), float(y * sy)) for x, y in pts], fill=rgb)
    return np.asarray(img.resize((out_w, out_h), Image.BOX))


def color_error(rendered: np.ndarray, rgb: np.ndarray, alpha: np.ndarray,
                main_rgb: tuple[int, int, int]) -> dict:
    a = (alpha.astype(np.float64) / 255.0)[..., None]
    ref = rgb * a + np.array(main_rgb) * (1 - a)
    de = np.linalg.norm(srgb_to_lab(rendered) - srgb_to_lab(ref), axis=-1)
    # Pixels outside the part's surface (left at the magenta background) don't count.
    de = de[~np.all(rendered == (255, 0, 255), axis=-1)]
    return {"mean_dE": float(de.mean()), "p95_dE": float(np.percentile(de, 95)),
            "bad_px_pct": float((de > 15).mean() * 100)}


def mesh_check(faces, work_w: float, work_h: float, digits: int = 6, domain=None) -> dict:
    """Edges used once must lie on the border; every other edge exactly twice.

    The border is the image rectangle, or `domain` (a shapely geometry in the
    same coords, e.g. the union of a curved part's cells) when given.
    """
    edges: Counter = Counter()
    area = 0.0
    for f in faces:
        pts = f[1]
        k = [tuple(p) for p in np.round(pts, digits).tolist()]
        x, y = pts[:, 0], pts[:, 1]
        area += 0.5 * float(x[:-1] @ y[1:] - y[:-1] @ x[1:] + x[-1] * y[0] - y[-1] * x[0])
        for i in range(len(k)):
            edges[tuple(sorted((k[i], k[(i + 1) % len(k)])))] += 1

    if domain is None:
        def on_border(e):
            (x1, y1), (x2, y2) = e
            return ((x1 == x2 and x1 in (0, work_w)) or (y1 == y2 and y1 in (0, work_h)))
        open_edges = sum(1 for e, n in edges.items() if n == 1 and not on_border(e))
        total = work_w * work_h
    else:
        border = _border(domain)
        once = np.array([e for e, n in edges.items() if n == 1], float).reshape(-1, 2, 2)
        # both ends and the middle of each edge used once
        p = np.concatenate([once[:, 0], once[:, 1], once.mean(1)]).reshape(3, -1, 2)
        on = shapely.dwithin(border, shapely.points(p), 1e-4).all(0)
        open_edges = int((~on & ~_t_junctions(once, ~on)).sum())
        total = domain.area

    over = sum(1 for n in edges.values() if n > 2)
    return {"open_edges": open_edges, "overused_edges": over,
            "area_ratio": area / total, "faces": len(faces)}


def _t_junctions(once: np.ndarray, check: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Which of the edges once (n, 2, 2) marked in check lie along other edges used once all the
    way: one side of a T-junction, a long edge met by shorter ones cut at extra points (a
    subdivided cell next to a whole one). The saved part has those closed (ldraw_out.close_cracks),
    so they are no open edge."""
    out = np.zeros(len(once), bool)
    idx = np.flatnonzero(check)
    if not len(idx):
        return out
    A, B = once[:, 0], once[:, 1]
    D = B - A
    L2 = np.maximum((D * D).sum(1), 1e-18)
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    fr = np.array([0.13, 0.37, 0.61, 0.87])
    for i in idx:
        pts = A[i] + fr[:, None] * D[i]  # points along edge i
        # only the edges whose box meets edge i's can run along a stretch of it
        tol = eps * np.sqrt(L2[i])
        j = np.flatnonzero((lo <= pts.max(0) + tol).all(1) & (hi >= pts.min(0) - tol).all(1))
        j = j[j != i]
        if not len(j):
            continue
        Aj, Dj = A[j], D[j]
        s = ((pts[:, None] - Aj[None]) * Dj[None]).sum(2) / L2[j][None]  # their place along those edges
        q = Aj[None] + s[..., None] * Dj[None]
        near = np.linalg.norm(q - pts[:, None], axis=2) < tol
        inside = (s > 0) & (s < 1) & near
        out[i] = inside.any(1).all()
    return out


_borders: OrderedDict = OrderedDict()  # a domain's outline, prepared: the UI checks the same part on every change


_borders_lock = threading.Lock()


def _border(domain):
    key = domain.wkb
    with _borders_lock:
        if key in _borders:
            _borders.move_to_end(key)
            return _borders[key]
    b = domain.boundary  # points within 1e-4 of it are on it (dwithin): no widened copy to make
    shapely.prepare(b)
    with _borders_lock:
        _borders[key] = b
        while len(_borders) > 16:
            _borders.popitem(last=False)
    return b
