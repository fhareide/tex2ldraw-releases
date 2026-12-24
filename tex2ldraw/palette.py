"""Image loading, colour quantisation and snapping to LDraw colour codes.

Colours are picked with a merge tree (see `_build_tree`/`_cut`), not a plain
k-means with a `max_colors` cap: a fixed set of fine "leaf" colours is found
first, then merged pairwise (cheapest pair first) all the way down to one.
Cutting that tree to `n` groups is exact (`n` groups in, `n` LDraw codes out)
and nested: asking for one more colour only ever splits the one group the
tree would split next, it never reshuffles the others. The number of groups
can also default to where the tree stops separating genuinely different
colours (`_auto_count`), and a user can pull a specific colour out of its
group by clicking a pixel of it (`split`, applied with `_apply_forced_split`).
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .colors import LDColor, srgb_to_lab

MAIN_COLOR = 16


TRANSPARENT = -1

LEAVES = 32      # fixed k-means clusters the colour tree is built from
AUTO_DE = 8.0    # Lab distance above which a tree split counts as a real colour (the automatic count)
SPLIT_DE = 20.0  # a split/keep colour further than this (Lab) from every leaf becomes a brand new one
NEAR_DE = 1.5    # candidates this close (Lab) to a group count as a tie, won by the more common colour
# A colour under the smallest share of the print still counts when it fills an area of its own:
# at least half its pixels inside it (_solidity) and this many working px. A small printed
# detail on a large print (a dog's tongue, 84 px of a 512 px torso wrap) is no speck.
SOLID_DETAIL = 0.5
SOLID_DETAIL_PX = 64


@dataclass
class Quantized:
    clusters: np.ndarray     # (H, W) colour cluster per working pixel, TRANSPARENT for clear
    cluster_rgb: np.ndarray  # (k, 3) mean source colour of each cluster
    cluster_codes: np.ndarray  # (k,) LDraw code each cluster snapped to
    cluster_pixels: np.ndarray  # (k,) working pixels per cluster
    scale: float             # resize factor applied to the source image
    source_rgb: np.ndarray   # (h, w, 3) original image, uint8
    source_alpha: np.ndarray # (h, w) original alpha, uint8
    work_rgb: np.ndarray     # (H, W, 3) resized image, uint8
    auto_count: int = 0      # colours the tree would pick on its own (0 colours = no opaque pixels)
    max_count: int = 0       # most distinct colours the tree has leaves for (the slider's top end)

    def codes(self, remap: dict[int, int] | None = None) -> np.ndarray:
        """Per-pixel LDraw codes; remap overrides cluster -> code (key -1 = transparent)."""
        remap = remap or {}
        table = np.array([remap.get(i, int(c)) for i, c in enumerate(self.cluster_codes)]
                         + [remap.get(TRANSPARENT, MAIN_COLOR)], np.int32)
        return table[self.clusters]  # index -1 picks the transparent entry


def load_image(path: str) -> tuple[np.ndarray, np.ndarray]:
    img = Image.open(path)
    img = img.convert("RGBA")
    a = np.asarray(img)
    return a[..., :3].copy(), a[..., 3].copy()


def _nearest(lab: np.ndarray, centers: np.ndarray, chunk: int = 65536) -> np.ndarray:
    out = np.empty(len(lab), np.int64)
    for i in range(0, len(lab), chunk):
        d = ((lab[i:i + chunk, None, :] - centers[None, :, :]) ** 2).sum(-1)
        out[i:i + chunk] = d.argmin(1)
    return out


def _solidity(labels: np.ndarray, k: int) -> np.ndarray:
    """Per cluster, the share of its pixels whose 8 neighbours are all in the same cluster.

    Anti-aliasing blends are bands one or two pixels wide (close to 0); a
    printed colour fills areas (well above it)."""
    inner = labels >= 0
    inner[0, :] = inner[-1, :] = inner[:, 0] = inner[:, -1] = False
    c = labels[1:-1, 1:-1]
    same = np.ones_like(c, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                same &= labels[1 + dy:labels.shape[0] - 1 + dy, 1 + dx:labels.shape[1] - 1 + dx] == c
    inner[1:-1, 1:-1] &= same
    total = np.bincount(labels[labels >= 0], minlength=k)
    return np.bincount(labels[inner], minlength=k) / np.maximum(total, 1)


def _dissolve_mixtures(centers: np.ndarray, counts: np.ndarray, max_frac: float = 0.15,
                       dist: float = 7.0, solid: np.ndarray | None = None,
                       min_solid: float = 0.2) -> np.ndarray:
    """Mask of clusters to keep: drops clusters that are blends of two others.

    Anti-aliased edges produce in-between colours (grey between black and
    white); those clusters sit close to the line joining two real colours and
    are much smaller than both endpoints. A cluster that fills areas of its own
    (solid, from _solidity) is a printed colour however it lines up: neutral
    greys always sit on the line from black to white.
    """
    keep = np.ones(len(centers), bool)
    total = counts.sum()
    order = np.argsort(counts)  # test the smallest clusters first
    for c in order:
        if counts[c] / total > max_frac or (solid is not None and solid[c] >= min_solid):
            continue
        others = [o for o in range(len(centers)) if keep[o] and o != c]
        best = None
        for ai, a in enumerate(others):
            for b in others[ai + 1:]:
                if counts[a] < counts[c] or counts[b] < counts[c]:
                    continue
                ab = centers[b] - centers[a]
                L2 = float(ab @ ab)
                if L2 < 1e-6:
                    continue
                t = float((centers[c] - centers[a]) @ ab) / L2
                if not 0.1 < t < 0.9:
                    continue
                dd = np.linalg.norm(centers[a] + t * ab - centers[c])
                if dd < dist and (best is None or dd < best):
                    best = dd
        if best is not None:
            keep[c] = False
    return keep


def _kmeans_leaves(olab: np.ndarray, H: int, W: int, opaque: np.ndarray,
                   min_cluster_frac: float, k: int = LEAVES) -> tuple[np.ndarray, np.ndarray]:
    """The image's fine colours (Lab centres, pixel counts), after dropping
    anti-aliasing blends and specks: the leaves the colour tree is built from.
    A speck is a colour with under min_cluster_frac of the opaque pixels that fills no
    area of its own (SOLID_DETAIL)."""
    rng = np.random.default_rng(0)
    sample = olab if len(olab) <= 200_000 else olab[rng.choice(len(olab), 200_000, replace=False)]
    kk = int(min(k, max(1, len(np.unique(sample.round(0), axis=0)))))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    cv2.setRNGSeed(0)
    _, _, centers = cv2.kmeans(sample, kk, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    assign = _nearest(olab, centers)
    counts = np.bincount(assign, minlength=kk)
    labels = np.full(H * W, TRANSPARENT, np.int32)
    labels[opaque] = assign
    solid = _solidity(labels.reshape(H, W), kk)
    alive = (counts / counts.sum() >= min_cluster_frac) | ((solid >= SOLID_DETAIL) & (counts >= SOLID_DETAIL_PX))
    alive &= counts > 0
    alive &= _dissolve_mixtures(centers.astype(np.float64), counts, solid=solid)
    return centers.astype(np.float64)[alive], counts[alive].astype(np.float64)


Merge = tuple[set, set, float]


def _build_tree(centers: np.ndarray, counts: np.ndarray) -> list[Merge]:
    """Greedy nearest-pair (Ward-weighted) agglomeration of the leaf colours.

    Returns the merges in the order performed, cheapest first (so the most
    different colours merge last): each is the two leaf-index sets joined and
    the Lab distance between their centres just before the merge.
    """
    groups = [{i} for i in range(len(centers))]
    gcenters = [centers[i] for i in range(len(centers))]
    gcounts = [float(counts[i]) for i in range(len(centers))]
    merges: list[Merge] = []
    while len(groups) > 1:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d2 = float(np.sum((gcenters[i] - gcenters[j]) ** 2))
                cost = gcounts[i] * gcounts[j] / (gcounts[i] + gcounts[j]) * d2
                if best is None or cost < best[0]:
                    best = (cost, i, j, d2 ** 0.5)
        _, i, j, dist = best
        merges.append((groups[i], groups[j], dist))
        n_ij = gcounts[i] + gcounts[j]
        c_ij = (gcenters[i] * gcounts[i] + gcenters[j] * gcounts[j]) / n_ij
        merged = groups[i] | groups[j]
        for k in sorted((i, j), reverse=True):
            del groups[k]; del gcenters[k]; del gcounts[k]
        groups.append(merged); gcenters.append(c_ij); gcounts.append(n_ij)
    return merges


def _auto_count(split_order: list[Merge], threshold: float = AUTO_DE) -> int:
    """1 plus the leading splits (undone coarsest-merge-first) whose two
    halves are more than `threshold` apart: real colours, not shading."""
    n = 1
    for _a, _b, dist in split_order:
        if dist <= threshold:
            break
        n += 1
    return n


def _cut(n_leaves: int, split_order: list[Merge], counts: np.ndarray, n: int) -> np.ndarray:
    """Stable group id per leaf for a cut of `n` groups.

    Id 0 is everything at n=1. Raising n by one always undoes exactly one more
    merge (the costliest still in place) and gives its smaller half the next
    id, so ids already handed out never change meaning, only shrink.
    """
    group_id = np.zeros(n_leaves, np.int64)
    next_id = 1
    for a, b, _dist in split_order[: max(0, n - 1)]:
        small, big = (a, b) if sum(counts[i] for i in a) <= sum(counts[i] for i in b) else (b, a)
        for leaf in small:
            group_id[leaf] = next_id
        next_id += 1
    return group_id


def _apply_forced_split(group_id: np.ndarray, leaf_lab: np.ndarray, leaf_counts: np.ndarray,
                        n_used: int, lab_pt: np.ndarray, new_de: float = SPLIT_DE
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Give the colour at `lab_pt` its own group, splitting whichever one it is
    currently part of. A no-op (same arrays, n_used unchanged) if it is
    already alone in its group."""
    if len(leaf_lab) == 0:
        return (np.array([n_used], np.int64), lab_pt.reshape(1, 3), np.zeros(1), n_used + 1)
    d = np.linalg.norm(leaf_lab - lab_pt, axis=1)
    i = int(d.argmin())
    if d[i] > new_de:  # nothing close enough: a brand new leaf, its own group
        leaf_lab = np.vstack([leaf_lab, lab_pt])
        leaf_counts = np.append(leaf_counts, 0.0)
        group_id = np.append(group_id, n_used)
        return group_id, leaf_lab, leaf_counts, n_used + 1
    members = np.flatnonzero(group_id == group_id[i])
    if len(members) <= 1 or np.linalg.norm(leaf_lab[members] - lab_pt, axis=1).max() <= new_de:
        return group_id, leaf_lab, leaf_counts, n_used  # whole group is already (close enough to) this colour
    rest = members[members != i]
    w = leaf_counts[rest]
    rest_center = np.average(leaf_lab[rest], axis=0, weights=w) if w.sum() > 0 else leaf_lab[rest].mean(0)
    clicked_center = leaf_lab[i]
    pull = (np.linalg.norm(leaf_lab[members] - clicked_center, axis=1)
            < np.linalg.norm(leaf_lab[members] - rest_center, axis=1))
    group_id = group_id.copy()
    group_id[members[pull]] = n_used
    return group_id, leaf_lab, leaf_counts, n_used + 1


def _group_centers(leaf_lab: np.ndarray, leaf_counts: np.ndarray, group_id: np.ndarray, n_groups: int) -> np.ndarray:
    out = np.zeros((n_groups, 3))
    for g in range(n_groups):
        m = group_id == g
        if not m.any():
            continue
        w = leaf_counts[m]
        out[g] = np.average(leaf_lab[m], axis=0, weights=w) if w.sum() > 0 else leaf_lab[m].mean(0)
    return out


def _assign_codes(group_lab: np.ndarray, cand_lab: np.ndarray, cand_codes: np.ndarray,
                  cand_ink: np.ndarray | None = None) -> np.ndarray:
    """One distinct LDraw code per group: the pairing that minimises total
    colour error (the Hungarian algorithm), so two groups never share a code.

    Near-duplicate colours (Blue and Blue_Violet are 1.2 apart in Lab) would
    otherwise be picked by noise in the group centre, so every candidate within
    NEAR_DE costs the same and the earlier one wins: candidates come in
    LDConfig order, which lists the core colours first. cand_ink: a second
    colour per candidate (NaN for none), how LEGO's textures render it; a group
    may match either."""
    g, c = len(group_lab), len(cand_lab)
    if g == 0:
        return np.zeros(0, cand_codes.dtype)
    if c == 0:
        return np.full(g, MAIN_COLOR, cand_codes.dtype)
    d = np.sqrt(((group_lab[:, None, :] - cand_lab[None, :, :]) ** 2).sum(-1))
    if cand_ink is not None:
        d = np.fmin(d, np.sqrt(((group_lab[:, None, :] - cand_ink[None, :, :]) ** 2).sum(-1)))
    cost = np.maximum(d, NEAR_DE) ** 2 + np.arange(c)[None, :] * 1e-9
    if c < g:  # not enough candidates (most codes dropped): repeat the pool so every group still gets one
        reps = -(-g // c)  # ceil
        cost = np.tile(cost, (1, reps))
        cand_codes = np.tile(cand_codes, reps)
    from scipy.optimize import linear_sum_assignment  # 0.3 s to import: not at the UI's start
    rows, cols = linear_sum_assignment(cost)
    out = np.empty(g, cand_codes.dtype)
    out[rows] = cand_codes[cols]
    return out


def snap_color(rgb, candidates: list[LDColor], inks: dict[int, tuple[int, int, int]]) -> int:
    """The code quantize gives a print of this one colour."""
    lab = lambda v: srgb_to_lab(np.array(v, np.float64))
    ink = np.array([lab(inks[c.code]) if c.code in inks else [np.nan] * 3 for c in candidates])
    return int(_assign_codes(lab([rgb]), lab([c.rgb for c in candidates]), np.array([c.code for c in candidates]), ink)[0])


def _force_codes(codes: np.ndarray, want: np.ndarray, group_lab: np.ndarray,
                 cand_lab: np.ndarray, cand_codes: np.ndarray) -> np.ndarray:
    """Make sure every code in `want` is used: whichever group is nearest to
    it (in Lab) takes it, whatever `_assign_codes` had put there instead."""
    codes = codes.copy()
    for code in want:
        if code in codes or not len(group_lab):
            continue
        match = cand_lab[cand_codes == code]
        if not len(match):
            continue
        gi = int(np.argmin(np.linalg.norm(group_lab - match[0], axis=1)))
        codes[gi] = code
    return codes


@dataclass
class _Prepared:
    """What quantize works from that only depends on the image: the working image and its colour tree."""
    scale: float
    up: np.ndarray           # (H, W, 3) working image
    olab: np.ndarray         # Lab of its opaque pixels, float32
    opaque: np.ndarray       # (H * W,) bool
    leaves: dict             # min_cluster_frac -> (leaf Lab, leaf counts, the tree's merges, leaf per opaque pixel)


# The UI quantises the same texture again on every colour count, keep, drop or split: the
# resize, Lab and k-means (most of the time) come from here then. A few images, as each holds
# its working image in Lab (~10 MB at 800 px).
_prepared: OrderedDict = OrderedDict()
_prepared_lock = threading.Lock()


def _frozen(a: np.ndarray) -> np.ndarray:
    """A read-only view: a cached array that something wrote to would change later results."""
    v = a.view()
    v.flags.writeable = False
    return v


def _prepare(rgb: np.ndarray, alpha: np.ndarray, target_size: int, max_scale: float, denoise: bool,
             upscale: str = "") -> _Prepared:
    h = hashlib.blake2b(digest_size=16)
    for a in (rgb, alpha):
        h.update(repr((a.shape, a.dtype.str)).encode())
        h.update(np.ascontiguousarray(a).data)
    key = (h.digest(), target_size, max_scale, denoise, upscale)
    with _prepared_lock:
        if key in _prepared:
            _prepared.move_to_end(key)
            return _prepared[key]
    hh, w = rgb.shape[:2]
    scale = float(min(max_scale, target_size / max(hh, w)))
    src = rgb
    clear = alpha < 128
    if clear.any() and not clear.all():
        # Transparent pixels often hold junk RGB; give them the nearest opaque
        # colour so resizing doesn't bleed a fringe into the artwork edges.
        from scipy import ndimage
        _, (iy, ix) = ndimage.distance_transform_edt(clear, return_indices=True)
        src = rgb[iy, ix]
    if denoise:
        src = cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(src), None, 5, 5, 7, 21)
    if upscale:  # larger and cleaned; scale stays relative to the source, so settings in source px still hold
        from . import upscale as upscale_mod
        src = upscale_mod.apply(src, upscale)
    if scale != 1 or upscale:
        size = (int(round(w * scale)), int(round(hh * scale)))
        up = cv2.resize(src, size, interpolation=cv2.INTER_CUBIC if size[0] > src.shape[1] else cv2.INTER_AREA)
        up_a = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)
    else:
        up, up_a = src, alpha
    opaque = up_a.reshape(-1) >= 128
    olab = srgb_to_lab(up.reshape(-1, 3)).astype(np.float32)[opaque]
    p = _Prepared(scale, _frozen(up), _frozen(olab), _frozen(opaque), {})
    with _prepared_lock:
        _prepared[key] = p
        while len(_prepared) > 6:
            _prepared.popitem(last=False)
    return p


def _leaves(p: _Prepared, min_cluster_frac: float) -> tuple[np.ndarray, np.ndarray, list[Merge], np.ndarray]:
    if min_cluster_frac not in p.leaves:
        H, W = p.up.shape[:2]
        leaf_lab, leaf_counts = _kmeans_leaves(p.olab, H, W, p.opaque, min_cluster_frac)
        merges = _build_tree(leaf_lab, leaf_counts) if len(leaf_lab) > 1 else []
        assign = _nearest(p.olab, leaf_lab.astype(np.float32)) if len(leaf_lab) else np.zeros(len(p.olab), np.int64)
        p.leaves[min_cluster_frac] = (_frozen(leaf_lab), _frozen(leaf_counts), merges, _frozen(assign))
    return p.leaves[min_cluster_frac]


def quantize(rgb: np.ndarray, alpha: np.ndarray, candidates: list[LDColor], *,
             colors: int = 0, fixed_palette: bool = False, target_size: int = 800,
             max_scale: float = 8.0, denoise: bool = False, upscale: str = "",
             min_cluster_frac: float = 0.0005, keep: list[LDColor] | None = None,
             drop: list[int] | None = None, split: list[tuple[int, int, int]] | None = None,
             inks: dict[int, tuple[int, int, int]] | None = None) -> Quantized:
    """Resize, build the colour tree and snap every group to an LDraw colour code.

    Upscaling an anti-aliased image with a smooth kernel before quantising puts
    the colour boundary where the 50% coverage line is, which gives sub-pixel
    edge placement for free. colors: how many LDraw colours the result has
    exactly (0 = let the tree decide, Quantized.auto_count). keep: LDraw
    colours the result must have (given their own colour as a split, then
    forced onto their code if the tree still picked something else). split:
    source RGBs that must each get their own colour, beyond `colors` (a pixel
    the user clicked; a no-op where one already has its own group). drop:
    codes the result must not have; a group that would have used one takes
    the next nearest instead. Keeping a colour wins over dropping it.
    inks: code -> the colour LEGO's textures give it (colors.lego_inks); a
    colour snaps to a code at either its LDConfig value or its ink.
    upscale: make the image larger first (upscale.py): "fast" (a sharp resize) or "learned" (a prototype).
    """
    keep = keep or []
    split = list(split or [])
    drop = [c for c in (drop or []) if c not in {k.code for k in keep}]
    prep = _prepare(rgb, alpha, target_size, max_scale, denoise, upscale)
    scale, up, olab, opaque = prep.scale, prep.up, prep.olab, prep.opaque
    H, W = up.shape[:2]

    cand_lab = srgb_to_lab(np.array([c.rgb for c in candidates], np.float64))
    cand_codes = np.array([c.code for c in candidates])
    inks = inks or {}
    cand_ink = np.array([srgb_to_lab(np.array(inks[c], np.float64)) if c in inks else [np.nan] * 3
                         for c in cand_codes.tolist()], np.float64).reshape(-1, 3)

    clusters = np.full(H * W, TRANSPARENT, np.int32)
    snap = np.zeros(0, np.int32)
    auto_count = max_count = 0
    if opaque.any():
        if fixed_palette:
            keep_rgb = np.array([c.rgb for c in keep], np.float64).reshape(-1, 3)
            has_ink = ~np.isnan(cand_ink[:, 0])  # an ink is one more centre for its code
            pal_lab = np.concatenate([cand_lab, srgb_to_lab(keep_rgb), cand_ink[has_ink]])
            pal_codes = np.concatenate([cand_codes, [c.code for c in keep], cand_codes[has_ink]]).astype(cand_codes.dtype)
            if drop and not np.isin(pal_codes, drop).all():  # no clusters here, so leave the colour out
                use = ~np.isin(pal_codes, drop)
                pal_lab, pal_codes = pal_lab[use], pal_codes[use]
            idx = _nearest(olab, pal_lab.astype(np.float32))
            _, first = np.unique(pal_codes, return_index=True)  # one cluster per code, whichever centre matched
            idx = first[np.searchsorted(np.unique(pal_codes), pal_codes[idx])]
            used, inv = np.unique(idx, return_inverse=True)
            snap = pal_codes[used]
            clusters[opaque] = inv
            auto_count = max_count = len(snap)
        else:
            leaf_lab, leaf_counts, merges, leaf_assign = _leaves(prep, min_cluster_frac)
            tree_leaves = leaf_lab
            max_count = max(len(leaf_lab), 1)
            split_order = list(reversed(merges))
            auto_count = _auto_count(split_order)
            n = colors if colors and colors > 0 else auto_count
            n = max(1, min(n, max_count))
            group_id = _cut(len(leaf_lab), split_order, leaf_counts, n) if len(leaf_lab) else np.zeros(0, np.int64)
            n_used = n if len(leaf_lab) else 0
            for c in keep:  # each gets its own group unless already snapping there on its own
                lab_pt = srgb_to_lab(np.array(c.rgb, np.float64))
                group_id, leaf_lab, leaf_counts, n_used = _apply_forced_split(
                    group_id, leaf_lab, leaf_counts, n_used, lab_pt)
            for rgb3 in split:
                lab_pt = srgb_to_lab(np.array(rgb3, np.float64))
                group_id, leaf_lab, leaf_counts, n_used = _apply_forced_split(
                    group_id, leaf_lab, leaf_counts, n_used, lab_pt)
            group_lab = _group_centers(leaf_lab, leaf_counts, group_id, n_used)
            use = ~np.isin(cand_codes, drop)
            codes = _assign_codes(group_lab, cand_lab[use], cand_codes[use], cand_ink[use])
            if keep:
                codes = _force_codes(codes, np.array([c.code for c in keep], cand_codes.dtype),
                                     group_lab, cand_lab, cand_codes)
            if leaf_lab is tree_leaves:  # no keep or split added a leaf
                assign = leaf_assign
            else:
                assign = _nearest(olab, leaf_lab.astype(np.float32)) if len(leaf_lab) else np.zeros(len(olab), np.int64)
            clusters[opaque] = group_id[assign] if len(group_id) else 0
            snap = codes
    k = len(snap)
    flat_rgb = up.reshape(-1, 3).astype(np.float64)
    m = clusters >= 0
    px = np.bincount(clusters[m], minlength=k)
    mean_rgb = np.stack([np.bincount(clusters[m], flat_rgb[m, i], k) for i in range(3)], 1) / np.maximum(px, 1)[:, None]
    return Quantized(clusters.reshape(H, W), mean_rgb.round().astype(np.uint8), snap.astype(np.int32), px,
                     scale, rgb, alpha, up, auto_count, max_count)
