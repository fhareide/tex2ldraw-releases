"""End-to-end conversion: image -> LDraw colour faces.

Two stages so an interactive UI can reuse the expensive one:
  quantize_image  colour clustering (depends on image + colour options)
  build_mesh      regions, outlines and triangles (depends on detail options
                  and on any cluster -> LDraw colour overrides)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from PIL import Image
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from .boundary import Chain, trace_chains
from .colors import LDColor, candidate_colors, lego_inks, load_ldconfig
from . import plain as plain_mod
from . import prims as prims_mod
from . import symmetry as symmetry_mod
from . import text as text_mod
from .mesh import MeshParams, build_polygons, polygons_from_vectors, region_chains, region_majority, triangulate
from .palette import MAIN_COLOR, TRANSPARENT, Quantized, load_image, quantize
from .regions import cut_edge_contacts, label_regions, merge_blend_slivers, merge_small
from .surfaces import Surface


@dataclass
class Options:
    colors: int = 0                    # exact number of LDraw colours; 0 = let the colour tree decide
    palette: list[int] | None = None   # fixed LDraw codes; skips clustering
    keep: list[int] = field(default_factory=list)  # LDraw codes the result must have
    drop: list[int] = field(default_factory=list)  # LDraw codes it must not have
    split: list[tuple[int, int, int]] = field(default_factory=list)  # source RGBs that must each get their own colour
    target_size: int = 800             # working resolution (long side, px)
    min_area: float = 6.0              # smallest kept region, in source px^2
    edge_cut: float = 0.0              # areas meeting the image edge only along less than this (source px) are cut off it; 0 = off
    tol: float = 0.5                   # simplification tolerance, source px
    smooth: float = 1.0                # staircase smoothing strength
    corner_angle: float = 125.0
    quads: bool = True
    triangulation: str = "fewest"      # TRIANGULATIONS: "fewest" faces, or "beautify" (few inner points, no thin fans)
    denoise: bool = False
    upscale: str = ""                  # before colour reduction (upscale.py): "" off, "fast", "learned" (a prototype)
    ldconfig: str | None = None
    remap: dict[int, int] = field(default_factory=dict)  # cluster -> LDraw code (-1 = transparent)
    offset_x: float = 0.0              # move the pattern right, % of texture width
    offset_y: float = 0.0              # move the pattern down, % of texture height
    scale: float = 100.0               # pattern size, %; below 100 leaves a margin (padding)
    scale_y: float | None = None       # height in %, when it differs from the width (scale)
    fill_frame: bool = False           # a padded texture is stretched over the whole frame instead (quantize_image)
    edge_fill: str = "neighbour"       # EDGE_FILLS: what fills the padding past a print that runs to the texture edge
    primitives: bool = False           # round shapes as disc / ring primitives (prims.py)
    prim_segments: str = "16/48"       # their resolution (prims.RESOLUTIONS): auto 16/48 or 8/16, or 8, 16, 48
    symmetry: bool = False             # mirror-symmetric output: half in a subpart, drawn twice (symmetry.py)
    sym_min: float = 0.8               # ... a region is forced symmetric when this share of it has a mirror counterpart
    sym_fix: list = field(default_factory=list)  # ... regions chosen by hand: (x, y, "keep" or "force"), working px
    text: bool = False                 # recognised words redrawn from font outlines (text.py); not with symmetry
    words: list = field(default_factory=list)    # ... words marked by hand: (text, (x0, y0, x1, y1) working px, font or "")
    text_font: str = ""                # ... in this text.FONTS name; "" = whichever installed one fits best

    def placement(self) -> tuple[float, float, float, float]:
        sy = self.scale if self.scale_y is None else self.scale_y
        return (round(self.offset_x, 4), round(self.offset_y, 4), round(self.scale, 4), round(sy, 4))


@dataclass
class Result:
    faces: list
    work_w: int
    work_h: int
    quant: Quantized
    colors: dict[int, LDColor]
    fallback_regions: int
    codes_used: list[int] = field(default_factory=list)
    surface: Surface | None = None  # in working px when set; faces then carry a cell index
    prims: list = field(default_factory=list)  # prims.Prim: type 1 lines that replace some of faces
    vectors: dict | None = None     # the outlines the faces were built from (see build_mesh), working px
    vector_errors: list[int] = field(default_factory=list)  # hand-edited regions that are not valid polygons
    symmetry: symmetry_mod.Symmetry | None = None  # set when the faces were made mirror-symmetric
    text: list[dict] = field(default_factory=list)  # with Options.text: each word found (text.Word.info)
    mirror_match: float | None = None  # without symmetry: how well the print matches its mirror image, where supported
    # (sx, sy, ox, oy): texture px = px * s - o, for the faces (to_tex) and for the vectors (vec_to_tex).
    # The faces are in the frame (padded texture); traced in texture space, the vectors are not.
    to_tex: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0)
    vec_to_tex: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0)
    # lines that follow the mesh: {chain index: where the colours now meet along the part's edges,
    # as the line's points (the vectors' working px)}, see follow_mesh
    follow: dict = field(default_factory=dict)


def prepare_surface(surface: Surface, w: int, h: int) -> tuple[Surface, tuple[int, int, int, int]]:
    """Surface for a w x h texture, plus the padding (left, top, right, bottom) it needs.

    When the part's surface reaches past the texture edges (a fitted UV map
    can), the texture is padded by repeating its edge pixels, as LEGO's renderer
    clamps UVs outside 0..1, and the surface is shifted into the padded frame.
    Some prints bleed past the edges this way (15068's 1086411 maps the texture
    to UVs -0.039..1.039, so its opaque edges reach the part's sides); a
    transparent edge stays transparent, i.e. part colour.
    """
    s = surface.scaled(w, h) if surface.tex_size != (w, h) else surface
    pad = s.padding()
    if any(pad):
        s = s.shifted(pad[0], pad[1], (w + pad[0] + pad[2], h + pad[1] + pad[3]))
    return s, pad


def place_pattern(rgb: np.ndarray, alpha: np.ndarray, offset_x: float, offset_y: float,
                  scale: float, scale_y: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Move and scale the artwork inside its texture; uncovered pixels become transparent.

    Offsets are % of the texture size, scale is % about the centre (scale_y,
    when given, scales the height separately). The part and its mapping stay
    put, so this nudges where the print lands on it.
    """
    scale_y = scale if scale_y is None else scale_y
    if offset_x == 0 and offset_y == 0 and scale == 100 and scale_y == 100:
        return rgb, alpha
    h, w = alpha.shape
    s, t = scale / 100.0, scale_y / 100.0
    M = np.array([[s, 0, (1 - s) * w / 2 + offset_x / 100 * w],
                  [0, t, (1 - t) * h / 2 + offset_y / 100 * h]])
    whole_px = s == 1 and t == 1 and float(M[0, 2]).is_integer() and float(M[1, 2]).is_integer()
    interp = cv2.INTER_NEAREST if whole_px else cv2.INTER_CUBIC
    rgb = cv2.warpAffine(rgb, M, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(alpha, M, (w, h), flags=cv2.INTER_NEAREST if whole_px else cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rgb, alpha


RIM_LEAST = 0.8  # of a side's rim strength: a pixel fainter than this is the print's own outline ending
RIM_NOISE = 0.08  # ... with this much to spare, as a very faint rim varies by about as much as it is


def _solid_edges(rgb: np.ndarray, alpha: np.ndarray, pad, fringe: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """On each side that gets padded, the anti-aliased rim (up to `fringe` px fainter than the
    first mostly opaque pixel) takes that pixel's colour, so a print that runs to the texture
    edge carries on into the padding instead of stopping at a transparent rim. The rim is as faint
    all along a side; an outline that only comes near the edge, a corner or a curve, fades more
    than that and stays as drawn (issue #87: black feet on the corners of 87079pr0156)."""
    rgb, alpha = rgb.copy(), alpha.copy()
    for side, n in zip("ltrb", pad):
        if not n:
            continue
        # View the side as rows 0, 1, 2 ... going inwards.
        a, c = {"l": (alpha.T, rgb.transpose(1, 0, 2)), "t": (alpha, rgb),
                "r": (alpha.T[::-1], rgb.transpose(1, 0, 2)[::-1]), "b": (alpha[::-1], rgb[::-1])}[side]
        solid, full = a[fringe] >= 128, a[fringe] >= 250
        near = a[:fringe] / np.maximum(a[fringe], 1.0)  # each row's strength, of the solid pixel's
        rim = np.percentile(near[:, full], 90, axis=1) if full.any() else np.zeros(fringe)
        runs_on = solid.copy()
        for i in reversed(range(fringe)):  # outwards: what stops at one row does not start again
            runs_on &= near[i] >= min(RIM_LEAST * rim[i], rim[i] - RIM_NOISE)
            for end, beside in ((np.s_[:fringe], fringe), (np.s_[-fringe:], -fringe - 1)):
                runs_on[end] |= solid[end] & runs_on[beside]  # a corner is faint both ways: as the pixel beside it
            m = runs_on & (a[i] < a[fringe])
            a[i][m] = a[fringe][m]
            c[i][m] = c[fringe][m]
    return rgb, alpha


def _load_print(path: str) -> tuple[np.ndarray, np.ndarray]:
    """The texture, its faint rim filled in on every side the print runs to (_solid_edges).
    Many textures have a nearly transparent outermost px row round a print that fills them
    (36036's 1086397): left as it is, it became a thin frame of part colour round the print."""
    return _solid_edges(*load_image(path), (1, 1, 1, 1))


def uncovered_sides(w: int, h: int, offset_x: float, offset_y: float, scale: float,
                    scale_y: float | None = None) -> tuple[bool, bool, bool, bool]:
    """(left, top, right, bottom): the sides of a w x h texture that place_pattern leaves a gap
    along (the artwork moved or shrunk away from that edge)."""
    scale_y = scale if scale_y is None else scale_y
    s, t = scale / 100.0, scale_y / 100.0
    x0, y0 = (1 - s) * w / 2 + offset_x / 100 * w, (1 - t) * h / 2 + offset_y / 100 * h
    eps = 1e-6
    return x0 > eps, y0 > eps, x0 + s * w < w - eps, y0 + t * h < h - eps


# What fills the padding past a print that runs to the texture edge (Options.edge_fill):
# "neighbour": areas with a long stretch on the edge carry on into it, and a stroke that only
# touches the edge (shorter than EDGE_SHORT of the side) stops there, its bit taken by the area
# next to it; "repeat": every area carries on, as LEGO's clamped UVs do (streaks); "part": part colour.
EDGE_FILLS = ("neighbour", "repeat", "part")
EDGE_SHORT = 0.06


def _edge_lines(rgb: np.ndarray, alpha: np.ndarray, pad, sides) -> tuple[np.ndarray, np.ndarray]:
    """The padded rgb, alpha (edge-padded by pad) with the strips on sides taken from the texture's
    edge line median-filtered along it, so a thin stroke ending at the edge doesn't streak out (the
    pixel version of "neighbour")."""
    from scipy.ndimage import median_filter
    l, t, r, b = pad
    h, w = alpha.shape
    P = np.pad(rgb, ((t, b), (l, r), (0, 0)), mode="edge")
    A = np.pad(alpha, ((t, b), (l, r)), mode="edge")
    H, W = A.shape

    def calm(line, a):
        k = max(3, int(2 * len(a) * EDGE_SHORT) | 1)  # a median drops what is under half its window
        return median_filter(line, size=(k, 1), mode="nearest"), median_filter(a, size=k, mode="nearest")
    for on, n, (line, a), put in (
            (sides[0], l, (rgb[:, 0], alpha[:, 0]), lambda x, y: (np.s_[t:t + h, :l], x[:, None], y[:, None])),
            (sides[1], t, (rgb[0], alpha[0]), lambda x, y: (np.s_[:t, l:l + w], x[None], y[None])),
            (sides[2], r, (rgb[:, -1], alpha[:, -1]), lambda x, y: (np.s_[t:t + h, W - r:], x[:, None], y[:, None])),
            (sides[3], b, (rgb[-1], alpha[-1]), lambda x, y: (np.s_[H - b:, l:l + w], x[None], y[None]))):
        if on and n:
            sl, x, y = put(*calm(line, a))
            P[sl], A[sl] = x, y
    return P, A


def placed_image(path: str, opt: Options, pad: tuple[int, int, int, int] = (0, 0, 0, 0)) -> tuple[np.ndarray, np.ndarray]:
    """(rgb, alpha) of the texture moved and scaled (opt.placement) and padded: the frame the
    faces are in, at the texture's own resolution."""
    if any(pad) and opt.fill_frame:
        # Stretched over the padded frame: the print reaches every side, nothing is repeated.
        rgb, alpha = _load_print(path)
        h, w = alpha.shape
        W, H = w + pad[0] + pad[2], h + pad[1] + pad[3]
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_CUBIC)
        alpha = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_LINEAR)
        rgb, alpha = place_pattern(rgb, alpha, *opt.placement())
        pad = (0, 0, 0, 0)
    else:
        rgb, alpha = place_pattern(*_load_print(path), *opt.placement())
    if any(pad):
        # The print bleeds into the padding only where it reaches the texture edge: a side the
        # placement leaves a gap along keeps part colour out there, however thin the gap (a
        # half-covered edge pixel would otherwise be repeated out to the frame).
        gap = uncovered_sides(alpha.shape[1], alpha.shape[0], *opt.placement())
        rgb, alpha = _solid_edges(rgb, alpha, [0 if g else n for g, n in zip(gap, pad)])
        l, t, r, b = pad
        if opt.edge_fill == "neighbour":
            rgb, alpha = _edge_lines(rgb, alpha, pad, [not g for g in gap])
        else:
            rgb = np.pad(rgb, ((t, b), (l, r), (0, 0)), mode="edge")
            alpha = np.pad(alpha, ((t, b), (l, r)), mode="edge")  # clamped, like the UVs (prepare_surface)
        H, W = alpha.shape
        for g, sl in zip(gap, [np.s_[:, :l], np.s_[:t, :], np.s_[:, W - r:], np.s_[H - b:, :]]):
            if g or opt.edge_fill == "part":
                alpha[sl] = 0
    return rgb, alpha


def quantize_image(path: str, opt: Options, colors: dict[int, LDColor],
                   pad: tuple[int, int, int, int] = (0, 0, 0, 0), placed: bool = True) -> Quantized:
    """The texture's colours. placed: moved and scaled (opt.placement) and padded, the frame the
    faces are in (symmetry and older edited vectors are traced there). Otherwise the texture as it
    is: build_mesh places the outlines instead (Placed)."""
    if not placed:
        rgb, alpha = _load_print(path)
        return quantize(rgb, alpha, candidate_colors(colors, opt.palette), colors=opt.colors,
                        fixed_palette=bool(opt.palette), target_size=opt.target_size, denoise=opt.denoise, upscale=opt.upscale,
                        keep=[colors[c] for c in dict.fromkeys(opt.keep) if c in colors],
                        drop=list(dict.fromkeys(opt.drop)), split=opt.split, inks=lego_inks())
    rgb, alpha = placed_image(path, opt, pad)
    return quantize(rgb, alpha, candidate_colors(colors, opt.palette), colors=opt.colors,
                    fixed_palette=bool(opt.palette), target_size=opt.target_size, denoise=opt.denoise, upscale=opt.upscale,
                    keep=[colors[c] for c in dict.fromkeys(opt.keep) if c in colors],
                    drop=list(dict.fromkeys(opt.drop)), split=opt.split, inks=lego_inks())


def wants_placed(opt: Options, vectors: dict | None) -> bool:
    """Whether build_mesh needs the placed quantisation (quantize_image): a symmetric trace, or
    vectors edited before placement moved to after vectorizing (no "space": "texture")."""
    return opt.symmetry if vectors is None else vectors.get("space") != "texture"


@dataclass
class Placed:
    """Where outlines traced on the texture land in the frame the faces are made in (the padded
    texture, in working px): frame px = px * k + t. W x H is the frame."""
    W: int
    H: int
    k: tuple[float, float] = (1.0, 1.0)
    t: tuple[float, float] = (0.0, 0.0)
    to_tex: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0)
    # (left, top, right, bottom): padded sides the print runs off, like the clamped UVs
    # (quantize_image pads with the edge pixels when placed): see _bleed
    bleed: tuple[bool, bool, bool, bool] = (False, False, False, False)
    size: tuple[int, int] = (0, 0)  # the traced texture, working px (W0, H0)
    neighbour: bool = True  # Options.edge_fill "neighbour": short edge contacts don't bleed (_edge_owners)

    @property
    def identity(self) -> bool:
        return self.k == (1.0, 1.0) and self.t == (0.0, 0.0)

    def pt(self, p) -> np.ndarray:
        return np.asarray(p, float) * self.k + self.t


def placed_frame(q: Quantized, opt: Options, pad=(0, 0, 0, 0), placed: bool = False) -> Placed:
    """The Placed for q: placement (opt.placement, % of the texture or, stretched with fill_frame,
    of the whole frame) done to the outlines rather than to the image. Identity when q is placed."""
    h, w = q.source_alpha.shape
    H0, W0 = q.clusters.shape
    if placed:  # already in the frame: the source is the padded texture
        return Placed(W0, H0, to_tex=(w / W0, h / H0, pad[0], pad[1]))
    l, t, r, b = pad
    Wt, Ht = w + l + r, h + t + b
    W, H = int(round(Wt * W0 / w)), int(round(Ht * H0 / h))
    fx, fy = W / Wt, H / Ht
    R = (0.0, 0.0, float(W), float(H)) if opt.fill_frame and any(pad) else (l * fx, t * fy, (l + w) * fx, (t + h) * fy)
    Rw, Rh = R[2] - R[0], R[3] - R[1]
    ox, oy, sx, sy = opt.placement()
    kx, ky = Rw / W0 * sx / 100, Rh / H0 * sy / 100
    tx = R[0] + Rw / 2 - W0 / 2 * kx + ox / 100 * Rw
    ty = R[1] + Rh / 2 - H0 / 2 * ky + oy / 100 * Rh
    gap = uncovered_sides(w, h, *opt.placement())
    off = opt.fill_frame or opt.edge_fill == "part"
    bleed = (False,) * 4 if off else tuple(bool(n) and not g for n, g in zip(pad, gap))
    return Placed(W, H, (kx, ky), (tx, ty), (Wt / W, Ht / H, l, t), bleed, (W0, H0), opt.edge_fill == "neighbour")


# The texture's sides (l, t, r, b): their ends as fractions of (W0, H0) and the axis along them.
_EDGES = ((((0, 0), (0, 1)), 1), (((0, 0), (1, 0)), 0), (((1, 0), (1, 1)), 1), (((0, 1), (1, 1)), 0))
# Its corners and the two sides at each: the vertical one first.
_CORNERS = (((0, 0), (0, 1)), ((1, 0), (2, 1)), ((1, 1), (2, 3)), ((0, 1), (0, 3)))


def _contacts(p: Polygon, i: int, P: Placed) -> list[tuple[float, float]]:
    """The stretches (a, c) of side i of the texture that p's outline runs along."""
    W0, H0 = P.size
    line = LineString([(x * W0, y * H0) for x, y in _EDGES[i][0]])
    seg, out = p.boundary.intersection(line), []
    for g in getattr(seg, "geoms", [seg]):
        if g.geom_type == "LineString" and g.length > 1e-9:
            v = np.asarray(g.coords)[:, _EDGES[i][1]]
            out.append((float(v.min()), float(v.max())))
    return out


def _own_edges(p: Polygon, P: Placed) -> dict:
    """What p bleeds by itself ("repeat"): every stretch of a bleeding side it runs along, and the
    corners it holds where both sides bleed."""
    W0, H0 = P.size
    segs = [(i, a, c) for i in range(4) if P.bleed[i] for a, c in _contacts(p, i, P)]
    corners = [k for k, ((x, y), (u, v)) in enumerate(_CORNERS)
               if P.bleed[u] and P.bleed[v] and p.intersects(Point(x * W0, y * H0))]
    return {"segs": segs, "corners": corners}


def _edge_owners(polys: list, P: Placed) -> dict:
    """"neighbour": each bleeding side cut into runs of one region each (None: nothing printed
    there). A run shorter than EDGE_SHORT of the side (a stroke ending at the edge) goes to the
    nearest long run, so its bit of the padding takes that region's colour, or part colour where
    that is nothing; a side with no long run keeps its own. -> {region: edges for _bleed}."""
    W0, H0 = P.size
    own, ends = {}, {}  # ends: side -> (region at its start, region at its end)
    for i in range(4):
        if not P.bleed[i]:
            continue
        L = H0 if _EDGES[i][1] else W0
        segs = sorted((a, c, r) for r, p in enumerate(polys) if p is not None for a, c in _contacts(p, i, P))
        runs, x = [], 0.0
        for a, c, r in segs:
            if a > x + 1e-6:
                runs.append([x, a, None])
            a = max(a, x)
            if c <= a + 1e-9:
                continue
            if runs and runs[-1][2] == r and runs[-1][1] >= a - 1e-6:
                runs[-1][1] = c
            else:
                runs.append([a, c, r])
            x = c
        if x < L - 1e-6:
            runs.append([x, L, None])
        thr = EDGE_SHORT * L
        long_ = [k for k, (a, c, _) in enumerate(runs) if c - a >= thr]
        owner = [r for _, _, r in runs]
        if long_:
            for k, (a, c, _) in enumerate(runs):
                if c - a < thr:
                    j = min(long_, key=lambda j: a - runs[j][1] if j < k else runs[j][0] - c)
                    owner[k] = runs[j][2]
        for (a, c, _), r in zip(runs, owner):
            if r is not None:
                own.setdefault(r, {"segs": [], "corners": []})["segs"].append((i, a, c))
        ends[i] = (owner[0], owner[-1]) if runs else (None, None)
    # a corner goes with the run at that end of its vertical side
    for k, ((x, y), (u, v)) in enumerate(_CORNERS):
        if P.bleed[u] and P.bleed[v]:
            r = ends[u][y]
            if r is not None:
                own.setdefault(r, {"segs": [], "corners": []})["corners"].append(k)
    return own


def _bleed(p: Polygon, P: Placed, edges: dict | None = None) -> Polygon:
    """p (texture working px) carried on past the bleeding sides of the texture along the stretches
    in edges (default: its own, _own_edges) and over its corners there, so the padding takes the
    colour of the print's edge (as LEGO clamps the UVs) instead of part colour round the print."""
    W0, H0 = P.size
    big = 4.0 * max(P.W / P.k[0], P.H / P.k[1])
    edges = _own_edges(p, P) if edges is None else edges
    strip = (lambda a, c: box(-big, a, 0, c), lambda a, c: box(a, -big, c, 0),
             lambda a, c: box(W0, a, W0 + big, c), lambda a, c: box(a, H0, c, H0 + big))
    add = [strip[i](a, c) for i, a, c in edges["segs"]]
    for k in edges["corners"]:
        cx, cy = _CORNERS[k][0][0] * W0, _CORNERS[k][0][1] * H0
        dx, dy = (big if cx else -big), (big if cy else -big)
        add.append(box(min(cx, cx + dx), min(cy, cy + dy), max(cx, cx + dx), max(cy, cy + dy)))
    return unary_union([p, *add]) if add else p


def _place(P: Placed, polys: list, region_codes: np.ndarray, bg_code: int, fits: dict | None,
           by_region: list | None):
    """polys (texture working px) moved into the frame by P and cut to it; what the print leaves
    of the frame becomes one more region of bg_code (part colour). A region cut into pieces
    becomes one region per piece (same code). Primitive fits go along; a region cut by the frame
    drops them. -> (polys, region_codes, fits, by_region)."""
    M = [P.k[0], 0, 0, P.k[1], P.t[0], P.t[1]]
    frame = box(0, 0, P.W, P.H)
    out, codes, cut = [], list(map(int, region_codes)), set()
    extra = []
    owners = _edge_owners(polys, P) if any(P.bleed) and P.neighbour else None
    for r, p in enumerate(polys):
        if p is None:
            out.append(None)
            continue
        if any(P.bleed):
            p = _bleed(p, P, None if owners is None else owners.get(r, {"segs": [], "corners": []}))
        g = affinity.affine_transform(p, M)
        if not frame.contains(g):
            g = g.intersection(frame)
            cut.add(r)
        parts = [x for x in getattr(g, "geoms", [g]) if x.geom_type == "Polygon" and not x.is_empty and x.area > 1e-9]
        out.append(parts[0] if parts else None)
        extra += [(x, codes[r]) for x in parts[1:]]
    for x, c in extra:
        out.append(x); codes.append(c)
    # The background meets the print along every one of its outer vertices (no T-junctions).
    rest = frame.difference(unary_union([p for p in out if p is not None]))
    for x in getattr(rest, "geoms", [rest]):
        if x.geom_type == "Polygon" and x.area > 1e-6:
            out.append(x); codes.append(bg_code)
    if fits:
        A = np.diag(P.k)
        fits = {ci: replace(f, c=P.pt(f.c), A=A @ f.A) for ci, f in fits.items()}
        by_region = [[] if r in cut else cis for r, cis in enumerate(by_region)]
    return out, np.asarray(codes, np.int32), fits, by_region


def map_vectors(vectors: dict, scale: tuple[float, float], offset: tuple[float, float]) -> dict:
    """The vectors with every point p moved to p * scale + offset (working px <-> texture px), the
    outlines areas keep their colour from ("like") too."""
    f, o = np.array(scale, float), np.array(offset, float)
    move = lambda pts: (np.asarray(pts, float).reshape(-1, 2) * f + o).tolist()
    out = {**vectors, "chains": [{**c, "pts": move(c["pts"])} for c in vectors["chains"]]}
    if vectors.get("like"):
        out["like"] = {r: [move(ring) for ring in rings] for r, rings in vectors["like"].items()}
    if vectors.get("pins"):  # points pinned in the editor (releases #45)
        out["pins"] = move(vectors["pins"])
    return out


def build_mesh(q: Quantized, opt: Options, colors: dict[int, LDColor], surface: Surface | None = None,
               vectors: dict | None = None, pad=(0, 0, 0, 0), placed: bool = True) -> Result:
    """Faces for the quantised image.

    Result.vectors are the outlines: {"chains": [{"pts", "left", "right", "closed"}],
    "regions": n, "codes": each region's colour} in working px, each chain the shared border between regions left and
    right (-1: outside the image). Passing such vectors back (edited by hand) builds
    the faces from them instead of tracing the image: no simplifying, no primitives,
    each region coloured by the colour most of its pixels have now.
    placed: q is the placed quantisation (quantize_image), outlines and faces both in the frame.
    Otherwise the outlines are on the texture (vectors "space": "texture") and placement moves
    them into the frame (placed_frame) before the faces are made; pad is the frame's padding.
    """
    s = q.scale
    P = placed_frame(q, opt, pad, placed)
    if vectors is not None:
        return _mesh_from_vectors(q, opt, colors, surface, vectors, P)
    codes = merge_small(q.codes(opt.remap), opt.min_area * s * s)
    codes = merge_blend_slivers(codes, q.work_rgb, max_width=1.5 * max(s, 1.0))
    codes = merge_small(codes, opt.min_area * s * s)
    codes = cut_edge_contacts(codes, opt.edge_cut * s)
    if opt.symmetry and P.identity:
        res = _mesh_symmetric(q, opt, colors, surface, codes)
        if res is not None:
            res.to_tex = res.vec_to_tex = P.to_tex
            return res
    frame = None if opt.symmetry else symmetry_frame(surface, P.W, P.H)
    if frame and P.k[0] > 0:  # the frame's mirror line, on the texture
        frame = (int(round((frame[0] - P.t[0]) / P.k[0])),) + frame[1:]
    mirror_match = symmetry_mod.detect(codes, frame[0], search=0)[0] if frame and 0 < frame[0] < codes.shape[1] else None
    params = _params(q, opt)
    words = text_mod.find_words(text_mod.on_ground(q.work_rgb, q.source_alpha), codes, params.tol, opt.text_font,
                                marked=opt.words, read=opt.text) if opt.text or opt.words else []
    lettered = any(w.letters for w in words)
    if lettered:  # traced without the words' ink; their glyphs go on top after (text.overlay)
        codes = text_mod.erase(codes, words)
    labels = label_regions(codes)
    region_codes = np.zeros(labels.max() + 1, np.int32)
    region_codes[labels.ravel()] = codes.ravel()
    chains = trace_chains(labels)
    fits, by_region = None, None
    if opt.primitives and not lettered:
        tol = max(opt.tol, 0.5) * s
        by_region = region_chains(labels, chains)
        fits = prims_mod.find_fits(chains, by_region, tol, min_r=max(3 * s, 4.0), res=prims_mod.resolution(opt.prim_segments))
    simplified: list = []
    polys, fallback = build_polygons(labels, chains, params, fits, out_chains=simplified)
    if lettered:
        H0, W0 = codes.shape
        polys, region_codes = text_mod.overlay(polys, region_codes, words, W0, H0)
        vec = text_mod.vectors(polys, region_codes, W0, H0)
    else:
        vec = {"regions": int(len(region_codes)), "codes": region_codes.tolist(),
               "chains": [{"pts": np.asarray(simplified[i], float).tolist(), "left": int(c.left),
                           "right": int(c.right), "closed": bool(c.closed)} for i, c in enumerate(chains)]}
    if not placed:
        vec["space"] = "texture"
        polys, region_codes, fits, by_region = _place(P, polys, region_codes, _bg_code(opt), fits, by_region)
    W, H = P.W, P.H
    cells = None
    if surface is not None:
        surface = surface.scaled(W, H).merged()  # a flat face cuts nothing
        cells = surface.areas()
    owners: list[int] = []
    faces = triangulate(polys, region_codes, params, cells, owners=owners, flat=surface and surface.flat_maps())
    used = sorted(set(int(f[0]) for f in faces))
    found = prims_mod.region_prims(fits, by_region, polys, faces, owners,
                                   region_codes, cells) if fits else []
    return Result(faces, W, H, q, colors, fallback, used, surface, found, vec, mirror_match=mirror_match,
                  text=[w.info() for w in words], to_tex=P.to_tex, vec_to_tex=_vec_to_tex(q, P, placed))


def _bg_code(opt: Options) -> int:
    """The colour round a placed print: what the texture's transparent pixels get."""
    return int(opt.remap.get(TRANSPARENT, MAIN_COLOR))


def _vec_to_tex(q: Quantized, P: Placed, placed: bool) -> tuple[float, float, float, float]:
    if placed:
        return P.to_tex
    h, w = q.source_alpha.shape
    H0, W0 = q.clusters.shape
    return w / W0, h / H0, 0.0, 0.0


# How regions are split into triangles. "fewest": constrained Delaunay on the outline's own
# vertices (a disc comes out as fans of thin triangles from rim points). "beautify": inner points
# are added towards a 25 degree bound, then merged and dropped again while they still help
# (mesh._refine, mesh._reduce): a disc ends as a fan from its centre, about as many faces.
TRIANGULATIONS = {"fewest": 0.0, "beautify": 25.0}


def _params(q: Quantized, opt: Options) -> MeshParams:
    s = q.scale
    # The corner window must be an even number of lattice steps: an odd window cannot sit
    # symmetrically on a pixel staircase and sees a 60+ degree turn wherever its run
    # lengths change, so upscaled curves (k = 3 at 1.55x) came out full of false corners.
    return MeshParams(tol=max(opt.tol * s, 0.5), corner_k=2 * max(1, int(round(max(s, 1.0)))),
                      corner_angle=opt.corner_angle,
                      smooth_iters=int(round(opt.smooth * 2 * max(s, 1.0) ** 2)), make_quads=opt.quads,
                      refine=TRIANGULATIONS.get(opt.triangulation, 0.0), refine_size=2.0 * max(s, 1.0))


def symmetry_frame(surface: Surface | None, W: int, H: int) -> tuple[int, bool, Surface | None] | None:
    """(axis in working px, master half on the right, the surface in working px) for a mirror-symmetric
    mesh, or None where it is not supported. Flat parts mirror about the image centre."""
    if surface is None:
        return W // 2, True, None
    if surface.name not in symmetry_mod.SUPPORTED:
        return None
    s = surface.scaled(W, H)
    got = symmetry_mod.surface_axis(s, (W, H))
    if got is None:
        return None
    x, right = got
    return int(round(x)), right, s


def _mesh_symmetric(q: Quantized, opt: Options, colors: dict[int, LDColor], surface: Surface | None,
                    codes: np.ndarray) -> Result | None:
    """build_mesh for a mirror-symmetric part (symmetry.py): no primitives."""
    H, W = codes.shape
    frame = symmetry_frame(surface, W, H)
    if frame is None:
        return None
    a, right, surf = frame
    sm = symmetry_mod
    match, best_a, best_m = sm.detect(codes, a)
    sym_codes, zone, fixes, kept = sm.symmetrize(codes, a, right, tol=max(2.0, 1.5 * q.scale), min_score=opt.sym_min,
                                           fixes=opt.sym_fix)
    printed = codes != 16
    lay = sm.layout(sym_codes, zone, a)
    params = _params(q, opt)
    simplified: list = []
    _, fallback = build_polygons(lay.labels, lay.chains, params, None, out_chains=simplified)
    raw = [c.points for c in lay.chains]
    pts = [np.asarray(p, float) for p in simplified]
    back = {j: i for i, j in lay.pairs.items()}

    def mirror_all():
        for i, j in lay.pairs.items():
            pts[j] = sm.mirrored_chain(raw[i], pts[i], raw[j], a)
    mirror_all()
    n = int(lay.labels.max()) + 1
    for _ in range(4):
        chains = [Chain(p, c.left, c.right, c.closed) for p, c in zip(pts, lay.chains)]
        polys, bad = polygons_from_vectors(chains, n)
        if not bad:
            break
        # Those regions' outlines go back to the pixel staircase, on both sides of the axis.
        bad = set(bad)
        for ci, c in enumerate(lay.chains):
            if c.left in bad or c.right in bad:
                pts[back.get(ci, ci)] = raw[back.get(ci, ci)]
        mirror_all()
        fallback += len(bad)
    vec = {"regions": n, "codes": lay.region_codes.tolist(),
           "chains": [{"pts": np.asarray(p, float).tolist(), "left": int(c.left), "right": int(c.right),
                       "closed": bool(c.closed)} for p, c in zip(pts, lay.chains)]}
    # Cells: a flat face's margins round the print become their own (plain) cells, and every cell
    # is cut above and below the rows of what stays as printed, so the rest of it can be mirrored.
    cells = None
    box = plain_mod.print_box(codes, a)
    _, has_mirror = sm.mirror_src(W, a)
    kept_px = (zone >= sm.ASYM) & (sym_codes != 16) & has_mirror[None, :]
    if surf is not None:
        surf = sm.symmetric_surface(surf, a, right).merged()
        if box and len(surf.cells) <= 2:
            surf = plain_mod.framed(surf, box)
        surf = plain_mod.cut_rows(surf, plain_mod.kept_rows(kept_px, plain_mod.level_edges(c.poly for c in surf.cells)))
        cells = surf.areas()
    else:
        from shapely.geometry import box as rect
        flat_cells = plain_mod.box_cells(W, H, box) if box else [rect(0, 0, W, H)]
        ys = plain_mod.kept_rows(kept_px, plain_mod.level_edges(c.exterior.coords[:-1] for c in flat_cells))
        if box or ys:
            cells = plain_mod.cut_polys(flat_cells, ys)
    # Master side as it is; the mirror side's asymmetric regions in mirrored coordinates, so
    # their cuts along the cells are snapped exactly like the master half's (then mirrored back).
    z = lay.region_zone
    here = [p if z[r] in (sm.MASTER, sm.ASYM) else None for r, p in enumerate(polys)]
    there = [sm.mirror_polygon(p, a) if z[r] == sm.ASYM_M and p is not None else None for r, p in enumerate(polys)]
    owners: list[int] = []
    flat = surf.flat_maps() if surf is not None else None
    faces = triangulate(here, lay.region_codes, params, cells, owners=owners, flat=flat)
    # an asymmetric region is kept as printed, or there around what is kept
    area = np.bincount(lay.labels.ravel(), minlength=n)
    own = np.bincount(lay.labels.ravel(), kept.ravel().astype(float), minlength=n) * 2 > area

    def kind(o):
        return "sub" if z[o] == sm.MASTER else "parent" if own[o] else "adapt"
    kinds = [kind(o) for o in owners]
    find = sm.cell_finder(cells) if cells else None

    def mirrored(fs):
        return [sm.mirror_face(f, a, find(sm.mirror_pts(f[1], a)) if find else None) for f in fs]
    there_owners: list[int] = []
    there_faces = triangulate(there, lay.region_codes, params, cells, owners=there_owners, flat=flat)
    there_kinds = [kind(o) for o in there_owners]
    # cells where what stays around a kept area comes out the same on both sides go into the half
    same = sm.same_cells(faces, kinds, there_faces, there_kinds)
    kinds = ["sub" if k == "adapt" and len(f) > 2 and f[2] in same else k for f, k in zip(faces, kinds)]
    keep = [i for i, f in enumerate(there_faces) if f[2] not in same] if same else range(len(there_faces))
    other = mirrored([there_faces[i] for i in keep])
    copies = mirrored([f for f, k in zip(faces, kinds) if k == "sub"])
    faces = faces + other + copies
    kinds = sm.plain_kinds(faces, kinds + [there_kinds[i] for i in keep] + ["mirror"] * len(copies))
    used = sorted(set(int(f[0]) for f in faces))
    n_print = int(printed.sum())
    adapted = printed & (zone >= sm.ASYM) & ~kept
    info = sm.Symmetry(axis=a, master_right=right, match=match, best_axis=best_a, best_match=best_m,
                       asym_share=float((zone >= sm.ASYM).mean()),
                       forced=float((sym_codes != codes).sum() / n_print) if n_print else 0.0,
                       adapted=float(adapted.sum() / n_print) if n_print else 0.0,
                       kinds=kinds, unmatched=lay.unmatched, fixes=fixes)
    return Result(faces, W, H, q, colors, fallback, used, surf, [], vec, symmetry=info)


def _colour_like(region_codes: np.ndarray, polys, like: dict, codes: np.ndarray) -> None:
    """Regions moved or copied whole in the Vectors editor keep their colour (releases #30): like
    gives each one the outline rings it had (texture or working px, as the chains), and it takes
    the colour of the pixels in there, not of the ones it now lies over."""
    for r, rings in like.items():
        r = int(r)
        if not (0 <= r < len(region_codes)) or polys[r] is None:
            continue
        rs = [np.asarray(x, float) for x in rings if len(x) >= 3]
        if not rs:
            continue
        area = lambda a: abs(float(a[:, 0] @ np.roll(a[:, 1], -1) - a[:, 1] @ np.roll(a[:, 0], -1)))
        rs.sort(key=lambda a: -area(a))
        src = Polygon(rs[0], [x for x in rs[1:]]).buffer(0)
        if not src.is_empty:
            region_codes[r] = region_majority([src], codes, int(region_codes[r]))[0]


def _colour_set(region_codes: np.ndarray, colours: dict) -> None:
    """Areas given a colour by hand in the Vectors editor or the 3D view ({region: LDraw code}):
    that colour, whatever their pixels are."""
    for r, code in colours.items():
        r = int(r)
        if 0 <= r < len(region_codes) and code is not None:
            region_codes[r] = int(code)


def follow_mesh(polys: list, region_codes, chains: list[dict], cells: list[Polygon], to_frame,
                owner: list | None = None, decided: dict | None = None, beside: set | None = None,
                sides: dict | None = None, groups: list | None = None):
    """Lines that follow the part's mesh ("mesh": true in the Vectors editor): such a line cuts no
    triangle of the part. Each cell (a facet of the part) it crosses goes whole to whichever of
    the line's two areas covers more of it, so their colours meet along the part's own edges,
    wherever the line runs near them. Other areas in the cell are left as they are.
    to_frame: the chains' px to the frame's (the polys' and cells'). owner, when given, is filled
    with each new region's area from the vectors (a piece cut off keeps its area's). decided, when
    given, gets each such cell's colour {cell index: code}: where the texture folds, cells overlap,
    and a cell's faces are to be its colour whole even where another cell's colour is under them
    (follow_cells). beside, when given, gets the cells the lines only touch or whose texture lies
    over a decided cell's: left in one colour, they are one face too. sides, when given, gets per
    flagged line (its index in chains) which of its two areas each cell it crosses went to, for
    follow_paths. groups, when given, says per cell which triangle of the LDraw part it lies on
    (-1: its own): a triangle whose texture is in several cells goes whole to one area, all its
    cells together, as the part has no edge between them. -> (polys, region_codes)."""
    import shapely
    flagged = [(i, c) for i, c in enumerate(chains) if c.get("mesh") and int(c["left"]) >= 0 and int(c["right"]) >= 0]
    if not flagged:
        return polys, region_codes
    polys, codes = list(polys), list(map(int, region_codes))
    own = list(range(len(polys)))
    if owner is not None:
        owner[:] = own
    tree = shapely.STRtree(cells)
    tiny = 1e-9
    together: dict[int, list[int]] = {}
    for ci, g in enumerate(groups or ()):
        if g is not None and int(g) >= 0:
            together.setdefault(int(g), []).append(ci)

    def put(r, g):  # a region's new shape, all its pieces together while lines are laid
        parts = [x for x in getattr(g, "geoms", [g]) if x.geom_type == "Polygon" and x.area > tiny]
        polys[r] = None if not parts else parts[0] if len(parts) == 1 else MultiPolygon(parts)

    for i, c in flagged:
        a, b = int(c["left"]), int(c["right"])
        if a >= len(polys) or b >= len(polys):
            continue
        pts = np.asarray([to_frame(p) for p in c["pts"]], float)
        if len(pts) < 2:
            continue
        done = set()
        for ci in tree.query(LineString(pts), predicate="intersects"):
            pa, pb = polys[a], polys[b]
            if pa is None or pb is None:
                break
            ci = int(ci)
            if ci in done:
                continue
            members = together.get(int(groups[ci]), [ci]) if groups is not None and groups[ci] is not None and int(groups[ci]) >= 0 else [ci]
            done.update(members)
            A = sum(pa.intersection(cells[m]).area for m in members)
            B = sum(pb.intersection(cells[m]).area for m in members)
            if A <= tiny or B <= tiny:
                if beside is not None:
                    beside.update(members)
                continue
            win, lose = (a, b) if A >= B else (b, a)
            for m in members:
                cell = cells[m]
                if decided is not None:
                    decided[m] = codes[win]
                if sides is not None:
                    sides.setdefault(i, {})[m] = win
                # where another cell's texture lies over this one's (a fold) the areas stay as they are,
                # so that cell keeps its colours; this one's faces there get its colour all the same
                over = [(int(o), cell.intersection(cells[int(o)])) for o in tree.query(cell, predicate="intersects")
                        if int(o) != m and int(o) not in members]
                if beside is not None:
                    beside.update(o for o, x in over if x.area > tiny)
                over = [x for _, x in over if x.area > tiny]
                mine = cell.difference(unary_union(over)) if over else cell
                if polys[lose] is None:
                    continue
                got = polys[lose].intersection(mine)
                put(win, unary_union([polys[win], got]).buffer(0))
                put(lose, polys[lose].difference(mine).buffer(0))
    for r in range(len(polys)):  # then each piece a region: the biggest keeps its place, the others of its colour
        g = polys[r]
        if g is not None and g.geom_type == "MultiPolygon":
            parts = sorted(g.geoms, key=lambda x: -x.area)
            polys[r] = parts[0]
            for x in parts[1:]:
                polys.append(x); codes.append(codes[r]); own.append(own[r])
    if owner is not None:
        owner[:] = own
    return polys, np.asarray(codes, np.int32)


def _straight_corners(xyz: np.ndarray, tol: float = 2e-3) -> list[int]:
    """The corners of a ring (LDraw points) left when those lying on the straight line between
    their neighbours are dropped: a facet subdivided and merged again keeps such corners."""
    keep = list(range(len(xyz)))
    k = 0
    while len(keep) > 3 and k < len(keep):
        a, m, b = xyz[keep[k - 1]], xyz[keep[k]], xyz[keep[(k + 1) % len(keep)]]
        d = b - a
        L2 = float(d @ d)
        u = float((m - a) @ d) / L2 if L2 > 1e-12 else 0.0
        if L2 > 1e-12 and 0 < u < 1 and np.linalg.norm(a + u * d - m) < tol:
            del keep[k]
            k = max(0, k - 1)
        else:
            k += 1
    return keep


def follow_cells(faces: list, decided: dict, beside=(), cells: list | None = None, params=None, flat=None,
                 xyz=None) -> list:
    """The cells lines following the mesh decided (follow_mesh's decided), each one face of its
    colour: the part's facet whole, uncut, even where the texture folds over itself or the line
    used to run through it. So are the cells beside them (follow_mesh's beside) that came out in
    one colour but in pieces. xyz(cell index, px points) -> LDraw points: a facet's corners that
    lie on a straight edge of it on the part are left out, so a triangle of the part is one
    triangle again. Without cells: the faces as they are, recoloured."""
    if cells is None:
        return [(int(decided[f[2]]), *f[1:]) if len(f) > 2 and f[2] in decided else f for f in faces]
    from .mesh import _region_faces
    seen: dict[int, set] = {}
    count: dict[int, int] = {}
    for f in faces:
        if len(f) > 2:
            seen.setdefault(f[2], set()).add(int(f[0]))
            count[f[2]] = count.get(f[2], 0) + 1
    whole = {ci: int(code) for ci, code in decided.items()}
    for ci in beside:
        if ci not in whole and len(seen.get(ci, ())) == 1:
            whole[ci] = next(iter(seen[ci]))
    area2 = lambda q: float(q[:, 0] @ np.roll(q[:, 1], -1) - q[:, 1] @ np.roll(q[:, 0], -1))
    out = [f for f in faces if len(f) < 3 or f[2] not in whole]
    for ci, code in whole.items():
        got = [pts for pts, _ in _region_faces(cells[ci], params, cells, [ci], flat, 1e-6)]
        ring = np.asarray(cells[ci].exterior.coords, float)[:-1]
        if xyz is not None and got and len(ring) > 3 and len(cells[ci].interiors) == 0:
            keep = _straight_corners(np.asarray(xyz(ci, ring), float))
            if len(keep) < len(ring) and len(keep) in (3, 4):
                q = ring[keep]
                if (area2(q) > 0) != (area2(np.asarray(got[0], float)[:, :2]) > 0):
                    q = q[::-1]
                if len(q) == 3:
                    got = [q]
                else:
                    cr = [float(np.cross(q[(k + 1) % 4] - q[k], q[(k + 2) % 4] - q[(k + 1) % 4])) for k in range(4)]
                    convex = all(c > 0 for c in cr) or all(c < 0 for c in cr)
                    if convex and getattr(params, "make_quads", True):
                        got = [q]
                    elif convex:
                        got = [q[[0, 1, 2]], q[[0, 2, 3]]]
        out += [(code, np.asarray(pts, float).copy(), ci) for pts in got]
    return out


BORDER_SLACK = 0.1      # of an edge's length: how far off it a corner in its middle may lie (laid flat)
BORDER_SLACK_PX = 2.5   # ... and at most this, frame px
OFF_BORDER = 10.0       # how much dearer a mesh edge that is not between the line's two areas is to run along


def _mesh_border(cells: list, tree, side: dict, a: int, b: int, pa, pb, line: np.ndarray, xyz=None):
    """The part's own edges between the cells of area a and those of area b, corner to corner, from
    nearest the line's start to nearest its end: side says which area each cell the line crosses
    went to; a cell next to those is its area's when that covers most of it. None when those edges
    don't join up from one end to the other. xyz(cell index, px points) -> LDraw points: with it,
    points along the way that are no corner of the part (left on a cell's straight edge where the
    triangle's texture is in pieces) are left out. -> (n, 2) points, each a corner of the mesh."""
    import heapq
    near = set(side)
    for ci in side:
        near.update(int(o) for o in tree.query(cells[ci], predicate="intersects"))
    which = dict(side)
    for ci in near:
        if ci not in which:
            cell = cells[ci]
            A, B = pa.intersection(cell).area, pb.intersection(cell).area
            which[ci] = a if A > 0.5 * cell.area else b if B > 0.5 * cell.area else None
    key = lambda v: (round(float(v[0]), 3), round(float(v[1]), 3))
    rings = {ci: np.asarray(cells[ci].exterior.coords, float)[:-1] for ci in near}
    verts = np.array(sorted({key(v) for r in rings.values() for v in r}))
    edges: dict = {}
    for ci, r in rings.items():
        for k in range(len(r)):
            p, q = r[k], r[(k + 1) % len(r)]
            d = q - p
            L2 = float(d @ d)
            if L2 < 1e-12:
                continue
            # corners of other cells on this edge split it: the mesh has corners in the middle of a
            # neighbour's edge, and laid flat (unrolled) such a corner lands a little off that edge
            t = ((verts - p) @ d) / L2
            off = np.abs((verts - p)[:, 0] * d[1] - (verts - p)[:, 1] * d[0]) / np.sqrt(L2)
            slack = min(BORDER_SLACK_PX, BORDER_SLACK * np.sqrt(L2))
            on = np.flatnonzero((off < slack) & (t > 0.02) & (t < 0.98))
            stops = [key(p)] + [tuple(verts[j]) for j in on[np.argsort(t[on])]] + [key(q)]
            for u, v in zip(stops[:-1], stops[1:]):
                if u != v:
                    edges.setdefault(frozenset((u, v)), set()).add(which[ci])
    # the edges between the two areas' cells, and (far dearer) the mesh's other edges there: where
    # the areas stop meeting short of an end (a third one between them), the line goes on along
    # the mesh to the corner nearest that end
    graph: dict = {}
    border = 0
    for e, ws in edges.items():
        u, v = tuple(e)
        w = float(np.hypot(u[0] - v[0], u[1] - v[1]))
        if a in ws and b in ws:
            border += 1
        else:
            w *= OFF_BORDER
        graph.setdefault(u, []).append((v, w))
        graph.setdefault(v, []).append((u, w))
    if not border:
        return None
    nodes = np.array(list(graph))
    start = tuple(nodes[np.argmin(np.linalg.norm(nodes - line[0], axis=1))])
    goal = tuple(nodes[np.argmin(np.linalg.norm(nodes - line[-1], axis=1))])
    if start == goal:
        return None
    dist, prev, heap = {start: 0.0}, {}, [(0.0, start)]
    while heap:
        du, u = heapq.heappop(heap)
        if u == goal:
            break
        if du > dist.get(u, np.inf):
            continue
        for v, w in graph[u]:
            if du + w < dist.get(v, np.inf):
                dist[v], prev[v] = du + w, u
                heapq.heappush(heap, (du + w, v))
    if goal not in prev:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path = path[::-1]
    if xyz is not None:
        real = set()
        for ci, r in rings.items():
            real.update(key(r[k]) for k in _straight_corners(np.asarray(xyz(ci, r), float)))
        path = [p for k, p in enumerate(path) if k in (0, len(path) - 1) or p in real]
    return np.array(path, float)


def follow_paths(polys: list, chains: list[dict], to_frame, back, owner: list | None = None,
                 cells: list | None = None, sides: dict | None = None, xyz=None) -> dict[int, list]:
    """Where each line that follows the mesh now has its colours meet (after follow_mesh): the
    border of its two areas, along the part's edges, a point on each corner, the way the line
    runs, from the line's one end to its other (they stay where they are, so lines that meet it
    stay joined), in the line's px (back: the frame's px to the line's). owner: each poly's area
    from the vectors (follow_mesh's), so pieces cut off still count. With cells and sides
    (follow_mesh's) an open line is the mesh's own edges between its two areas' cells
    (_mesh_border): every point a corner of the mesh, its ends too when a corner is near (the
    lines that meet it there are moved along by the editor). {chain index: [[x, y], ...]}."""
    from shapely.ops import linemerge
    out = {}
    own = owner if owner is not None else list(range(len(polys)))
    n = max(own) + 1 if own else 0

    def area(r):
        return unary_union([p for p, o in zip(polys, own) if o == r and p is not None])

    tree = None
    if cells and sides:
        import shapely
        tree = shapely.STRtree(cells)

    for i, c in enumerate(chains):
        a, b = int(c["left"]), int(c["right"])
        if not c.get("mesh") or a < 0 or b < 0 or a >= n or b >= n:
            continue
        pa, pb = area(a), area(b)
        if pa.is_empty or pb.is_empty:
            continue
        if tree is not None and sides.get(i) and not c.get("closed"):
            line = np.asarray([to_frame(p) for p in c["pts"]], float)
            got = _mesh_border(cells, tree, sides[i], a, b, pa, pb, line, xyz)
            if got is not None and len(got) >= 2:
                # an end within a mesh edge or so of the border's end is that corner now; one further
                # off (the colours stop meeting short of it) stays, the border led to it
                reach = 1.5 * float(np.median(np.linalg.norm(np.diff(got, axis=0), axis=1)))
                head = [] if np.linalg.norm(got[0] - line[0]) <= reach else [line[0]]
                tail = [] if np.linalg.norm(got[-1] - line[-1]) <= reach else [line[-1]]
                pts = np.asarray(head + list(got) + tail, float)
                out[i] = np.round(np.array([back(p) for p in pts]), 3).tolist()
                continue
        g = pa.boundary.intersection(pb.buffer(1e-6))
        lines = [x for x in getattr(g, "geoms", [g]) if x.geom_type in ("LineString", "MultiLineString") and not x.is_empty]
        if not lines:
            continue
        u = unary_union(lines)
        m = linemerge(u) if u.geom_type == "MultiLineString" else u
        pieces = [x.simplify(1e-6, preserve_topology=False) for x in getattr(m, "geoms", [m]) if x.length > 1e-3]
        if not pieces:
            continue
        line = np.asarray([to_frame(p) for p in c["pts"]], float)
        if c.get("closed"):
            ring = next((x for x in pieces if x.is_ring), None)
            if ring is None or len(ring.coords) < 4:
                continue
            ring = np.asarray(ring.coords, float)[:-1]
            k = int(np.argmin(np.linalg.norm(ring - line[0], axis=1)))  # start where the line does, the same way round
            ring = np.r_[ring[k:], ring[:k]]
            sa = lambda q: float(q[:, 0] @ np.roll(q[:, 1], -1) - q[:, 1] @ np.roll(q[:, 0], -1))
            if np.sign(sa(ring)) != np.sign(sa(line[:-1])):
                ring = np.r_[ring[:1], ring[1:][::-1]]
            pts = np.r_[ring, ring[:1]]
        else:
            # the pieces in order along the line, each the line's way round, joined end to end
            along = LineString(line)
            order = []
            for x in pieces:
                q = np.asarray(x.coords, float)
                s0, s1 = along.project(Point(q[0])), along.project(Point(q[-1]))
                if s1 < s0:
                    q, s0, s1 = q[::-1], s1, s0
                order.append((s0 + s1, q))
            order.sort(key=lambda t: t[0])
            joined, near = [], 0.05  # px: as good as the same place
            for _, q in order:
                for p in q:
                    # back where it has been (a spur or a loop where the areas only touch): cut it out
                    back_to = next((k for k in range(len(joined) - 1, -1, -1) if np.linalg.norm(p - joined[k]) <= near), None)
                    if back_to is None:
                        joined.append(p)
                    else:
                        del joined[back_to + 1:]
            # where it turns straight back (a seam's sliver), it never went
            k = 1
            while 0 < k < len(joined) - 1:
                u, v = joined[k] - joined[k - 1], joined[k + 1] - joined[k]
                nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                if nv <= near or (nu > 0 and u @ v < -0.98 * nu * nv):
                    del joined[k]
                    k = max(1, k - 1)
                else:
                    k += 1
            joined = np.asarray(joined, float)
            if len(joined) >= 2:
                # a stretch of a longer line (the rest of it lies between the same two areas): only
                # the border alongside it, from nearest its one end to nearest its other
                from shapely.ops import substring
                whole = LineString(joined)
                s0, s1 = whole.project(Point(line[0])), whole.project(Point(line[-1]))
                joined = np.asarray(substring(whole, s0, s1).coords, float) if s1 - s0 > 1e-6 else joined[:0]
            if len(joined) < 2:
                continue
            # an end of the border no further off the line's end than the line runs from the mesh is
            # where that end now is; further off (the colours stop meeting short of it), the line's
            # end stays and the border is led to it
            wander = max(along.distance(Point(p)) for p in joined)
            reach = 1.5 * wander + 1e-3
            head = [] if np.linalg.norm(joined[0] - line[0]) <= reach else [line[0]]
            tail = [] if np.linalg.norm(joined[-1] - line[-1]) <= reach else [line[-1]]
            pts = np.asarray(head + list(joined) + tail, float)
        if len(pts) < 2:
            continue
        out[i] = np.round(np.array([back(p) for p in pts]), 3).tolist()
    return out


def _whole_triangles(surface: Surface, chains: list[dict], to_frame) -> Surface:
    """The surface with each triangle of the LDraw part that a line following the mesh runs
    through or next to as one cell again where its texture is in one place (whole_parents): such
    a line follows the part's own triangles, not the pieces their texture is mapped in."""
    lines = [LineString([to_frame(p) for p in c["pts"]]) for c in chains
             if c.get("mesh") and int(c["left"]) >= 0 and int(c["right"]) >= 0 and len(c["pts"]) >= 2]
    if not lines or not surface.subdivided:
        return surface
    import shapely
    from .surfaces import whole_parents
    areas = surface.areas()
    tree = shapely.STRtree(areas)
    hit = {int(ci) for ln in lines for ci in tree.query(ln, predicate="intersects")}
    near = set(hit)
    for ci in hit:
        near.update(int(o) for o in tree.query(areas[ci], predicate="intersects"))
    parents = {surface.cells[ci].parent for ci in near} - {-1}
    cells = whole_parents(surface.cells, parents)
    return surface if cells is surface.cells else surface._with(cells, surface.tex_size)


def _mesh_from_vectors(q: Quantized, opt: Options, colors: dict[int, LDColor], surface: Surface | None,
                       vectors: dict, P: Placed) -> Result:
    placed = vectors.get("space") != "texture"
    chains = [Chain(np.asarray(c["pts"], float).reshape(-1, 2), int(c["left"]), int(c["right"]), bool(c.get("closed")))
              for c in vectors["chains"]]
    polys, errors = polygons_from_vectors(chains, int(vectors["regions"]), pinch=True)
    codes = q.codes(opt.remap)
    region_codes = region_majority(polys, codes)
    _colour_like(region_codes, polys, vectors.get("like") or {}, codes)
    _colour_set(region_codes, vectors.get("colours") or {})
    vec = {**vectors, "codes": region_codes.tolist()}
    if not placed:
        polys, region_codes, _, _ = _place(P, polys, region_codes, _bg_code(opt), None, None)
    W, H = P.W, P.H
    cells = None
    to_frame = (lambda p: np.asarray(p, float)) if placed else P.pt
    if surface is not None:
        surface = surface.scaled(W, H).merged()  # a flat face cuts nothing
        surface = _whole_triangles(surface, vectors["chains"], to_frame)
        cells = surface.areas()
    follow, decided, beside, sides = {}, {}, set(), {}
    if cells:
        owner = []
        groups = [c.parent for c in surface.cells] if surface.subdivided else None
        polys, region_codes = follow_mesh(polys, region_codes, vectors["chains"], cells, to_frame, owner, decided, beside, sides, groups)
        back = (lambda p: p) if placed else (lambda p: (p - np.asarray(P.t)) / np.asarray(P.k))
        on_part = surface.cells
        follow = follow_paths(polys, vectors["chains"], to_frame, back, owner, cells, sides,
                              lambda ci, pts: on_part[ci].points(np.asarray(pts, float)))
    flat = surface and surface.flat_maps()
    faces = triangulate(polys, region_codes, _params(q, opt), cells, flat=flat)
    if decided:
        on_part = surface.cells
        faces = follow_cells(faces, decided, beside, cells, _params(q, opt), flat,
                             lambda ci, pts: on_part[ci].points(np.asarray(pts, float)))
    used = sorted(set(int(f[0]) for f in faces))
    return Result(faces, W, H, q, colors, 0, used, surface, [], vec, errors,
                  to_tex=P.to_tex, vec_to_tex=_vec_to_tex(q, P, placed), follow=follow)


def convert(path: str, opt: Options, surface: Surface | None = None) -> Result:
    colors = load_ldconfig(opt.ldconfig)
    pad = (0, 0, 0, 0)
    if surface is not None:
        w, h = Image.open(path).size
        surface, pad = prepare_surface(surface, w, h)
    return build_mesh(quantize_image(path, opt, colors, pad), opt, colors, surface)


CREASE_DEG = 40.0   # the part bends at least this much across an edge for it to be one a print follows
CREASE_REACH = 0.3  # how far off such an edge a line may run, in the size of the facets there


def crease_runs(surface: Surface, chains: list[dict], to_frame, reach: float = CREASE_REACH,
                angle: float = CREASE_DEG, detail: list | None = None) -> dict[int, list[list[int]]]:
    """The stretches of the lines that run along a crease of the part (candidates for Follow
    mesh): {chain index: [[k0, k1], ...]}, each from point k0 to point k1 of the line. A segment
    runs along a crease when, all the way along it, the part's facets a little to its left and to
    its right face ways at least angle degrees apart: the part bends there, as where a sole meets
    the boot. A little is reach times the size of the facets under the line (the root of their
    area), so the measure is the same on a fine mesh and a coarse one. A line that only crosses a
    crease has it at one spot, not all along. surface: in the frame's px; to_frame: the chains'
    px to it. detail, when given, gets (chain, segment, share of the segment on a crease)."""
    import shapely
    cells = surface.cells
    if not cells:
        return {}
    areas = surface.areas()
    tree = shapely.STRtree(areas)
    normals: dict[int, np.ndarray | None] = {}

    def normal(ci):
        if ci not in normals:
            c = cells[ci]
            ring = np.asarray((c.pieces[0][0] if c.pieces else c.poly), float)
            xyz = np.asarray((np.c_[ring, np.ones(len(ring))] @ np.asarray(c.pieces[0][1], float).T) if c.pieces
                             else c.points(ring), float)
            n = np.zeros(3)
            for k in range(len(xyz)):  # Newell
                p, q = xyz[k], xyz[(k + 1) % len(xyz)]
                n += np.cross(p, q)
            L = np.linalg.norm(n)
            normals[ci] = n / L if L > 1e-12 else None
        return normals[ci]

    def cell_at(p):
        hits = tree.query(Point(p), predicate="intersects")
        return int(hits[0]) if len(hits) else None

    cos = float(np.cos(np.radians(angle)))
    out = {}
    for i, c in enumerate(chains):
        if int(c["left"]) < 0 or int(c["right"]) < 0 or len(c["pts"]) < 2:
            continue
        pts = np.asarray([to_frame(p) for p in c["pts"]], float)
        on = []
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]
            d = b - a
            L = float(np.linalg.norm(d))
            if L < 1e-9:
                on.append(False)
                continue
            nrm = np.array([-d[1], d[0]]) / L
            n = max(3, min(12, int(np.ceil(L / 3))))
            good = 0
            for t in (np.arange(n) + 0.5) / n:
                m = a + t * d
                here = cell_at(m)
                size = np.sqrt(areas[here].area) if here is not None else 0.0
                off = max(0.75, reach * size)
                l, r = cell_at(m + off * nrm), cell_at(m - off * nrm)
                nl, nr = (normal(l) if l is not None else None), (normal(r) if r is not None else None)
                if nl is not None and nr is not None and l != r and abs(float(nl @ nr)) < cos:
                    good += 1
            share = good / n
            if detail is not None:
                detail.append((i, k, share))
            on.append(share >= 0.8)
        runs, k = [], 0
        while k < len(on):
            if not on[k]:
                k += 1
                continue
            k0 = k
            while k < len(on) and on[k]:
                k += 1
            runs.append([k0, k])
        if runs:
            out[i] = runs
    return out
