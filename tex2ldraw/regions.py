"""Turn a colour-code image into clean, 4-connected regions."""
from __future__ import annotations

import numpy as np

_FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])


def fix_diagonals(codes: np.ndarray) -> np.ndarray:
    """Remove 2x2 diagonal-only contacts so no region touches itself at a corner.

    A pattern like  A B / B' A  would make region A pinch at the shared corner,
    which breaks polygon assembly. Filling one off-diagonal pixel joins the two
    A pixels through an edge instead.
    """
    c = codes.copy()
    for _ in range(64):
        a, b = c[:-1, :-1], c[:-1, 1:]
        d, e = c[1:, :-1], c[1:, 1:]
        main = (a == e) & (b != a) & (d != a)
        anti = (b == d) & (a != b) & (e != b) & ~main
        if not main.any() and not anti.any():
            return c
        ys, xs = np.nonzero(main)
        c[ys, xs + 1] = c[ys, xs]
        ys, xs = np.nonzero(anti)
        c[ys, xs] = c[ys, xs + 1]
    return c


def label_regions(codes: np.ndarray) -> np.ndarray:
    """4-connected components; each region id maps to exactly one colour."""
    from scipy import ndimage  # 0.4 s to import: not at the UI's start
    labels = np.zeros(codes.shape, np.int32)
    nxt = 0
    for code in np.unique(codes):
        lab, n = ndimage.label(codes == code, structure=_FOUR)
        m = lab > 0
        labels[m] = lab[m] + nxt
        nxt += n
    return labels - 1


def _neighbour_counts(labels: np.ndarray):
    """(region, neighbour) pairs with the length of their shared border, sorted by region
    then neighbour; and where each region's rows start (region r: starts[r]:starts[r + 1])."""
    a = np.concatenate([labels[:, :-1].ravel(), labels[:-1, :].ravel()]).astype(np.int64)
    b = np.concatenate([labels[:, 1:].ravel(), labels[1:, :].ravel()]).astype(np.int64)
    m = a != b
    a, b = a[m], b[m]
    # each pair as one number: a 1-d unique sorts in the same order as unique(axis=0), far faster
    n = int(labels.max()) + 1
    key, cnt = np.unique(np.concatenate([a * n + b, b * n + a]), return_counts=True)
    uniq = np.stack([key // n, key % n], 1)
    return uniq, cnt, np.searchsorted(uniq[:, 0], np.arange(n + 1))


def merge_small(codes: np.ndarray, min_area: float) -> np.ndarray:
    """Absorb regions smaller than min_area pixels into their longest-border neighbour."""
    c = codes
    for _ in range(20):
        c = fix_diagonals(c)
        labels = label_regions(c)
        areas = np.bincount(labels.ravel())
        small = np.nonzero(areas < min_area)[0]
        if len(small) == 0:
            return c
        uniq, cnt, starts = _neighbour_counts(labels)
        region_code = np.zeros(len(areas), c.dtype)
        region_code[labels.ravel()] = c.ravel()
        target = {}
        # Merge smallest first; skip a region whose best neighbour is itself
        # being merged this pass so islands don't swap colours with each other.
        small_set = set(small.tolist())
        for r in sorted(small.tolist(), key=lambda r: areas[r]):
            rows = slice(starts[r], starts[r + 1])
            if starts[r] == starts[r + 1]:
                continue
            nb, n = uniq[rows, 1], cnt[rows]
            order = np.argsort(-n)
            for i in order:
                if nb[i] not in small_set or areas[nb[i]] > areas[r]:
                    target[r] = nb[i]
                    break
        if not target:
            return c
        newcode = region_code.copy()
        for r, t in target.items():
            newcode[r] = region_code[t]
        c = newcode[labels]
    return fix_diagonals(c)


def merge_blend_slivers(codes: np.ndarray, rgb: np.ndarray, max_width: float,
                        max_dist: float = 20.0) -> np.ndarray:
    """Remove thin regions whose colour is a blend of the two regions they separate.

    Anti-aliasing between, say, yellow and teal produces a 1-pixel strip of
    green that survives quantisation as a long, thin region. The test uses
    each region's mean image colour in sRGB (where resampling blends), since
    snapping to the LDraw palette can move a blend far from the line between
    its neighbours.

    The longer parts of a region thinner than max_width are tested on their own: an
    upscaled anti-aliased edge often leaves a 1-2 px fringe of a colour that
    also occurs as real artwork, and the fringe joins that artwork into one
    region that is wide on average.
    """
    from scipy import ndimage
    flat = rgb.reshape(-1, 3).astype(np.float64)
    side = max(2, int(np.ceil(max_width)))
    square = np.ones((side, side), bool)
    c = codes
    for it in range(3):
        thin = np.zeros(c.shape, bool)
        for code in np.unique(c) if it == 0 else ():  # later passes would eat into what the first one left
            m = c == code
            thin |= m & ~ndimage.binary_opening(m, square)
        key = c.astype(np.int64) * 2
        labels = label_regions(key + thin)
        small = np.bincount(labels.ravel()) < 2 * side * side  # stray pixels and tips, not fringes
        labels = label_regions(key + (thin & ~small[labels]))
        n = labels.max() + 1
        areas = np.bincount(labels.ravel(), minlength=n)
        region_code = np.zeros(n, c.dtype)
        region_code[labels.ravel()] = c.ravel()
        uniq, cnt, starts = _neighbour_counts(labels)
        perim = np.bincount(uniq[:, 0], weights=cnt, minlength=n)
        width = areas / np.maximum(perim / 2, 1)
        mean = np.stack([np.bincount(labels.ravel(), flat[:, i], n) for i in range(3)], 1) / np.maximum(areas, 1)[:, None]
        newcode = region_code.copy()
        changed = False
        for r in np.nonzero(width < max_width)[0]:
            nb, nc = uniq[starts[r]:starts[r + 1], 1], cnt[starts[r]:starts[r + 1]]
            other = region_code[nb] != region_code[r]
            nb, nc = nb[other], nc[other]
            if len(nb) < 2:
                continue
            o = np.argsort(-nc)[:2]
            ra, rb = nb[o[0]], nb[o[1]]
            ca, cb = region_code[ra], region_code[rb]
            if ca == cb or ra < 0 or rb < 0:
                continue
            A, B, X = mean[ra], mean[rb], mean[r]
            ab = B - A
            t = float((X - A) @ ab) / max(float(ab @ ab), 1e-9)
            if 0.05 < t < 0.95 and np.linalg.norm(A + t * ab - X) < max_dist:
                newcode[r] = ca if t < 0.5 else cb
                changed = True
        if not changed:
            break
        c = fix_diagonals(newcode[labels])
    return c


def cut_edge_contacts(codes: np.ndarray, width: float) -> np.ndarray:
    """Areas that meet the image edge only along stretches narrower than width px (a glow or a
    soft letter end running off the print) are cut off just above it: going in from each such
    stretch, the rows of the area narrower than width (at most width deep) go to the colour
    round them. Areas with one stretch at least that wide (the background, a stripe that runs
    off the print) keep all of theirs."""
    if width <= 0:
        return codes
    labels = label_regions(codes)
    c = codes.copy()
    # Each side turned so its edge is row 0 (views: writes go to c).
    sides = [(labels, c), (labels[::-1], c[::-1]), (labels.T, c.T), (labels.T[::-1], c.T[::-1])]
    runs = []  # (side, region, first column, end column)
    for si, (lab, _) in enumerate(sides):
        row = lab[0]
        cut = np.flatnonzero(np.diff(row)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(row)]):
            runs.append((si, int(row[a]), int(a), int(b)))
    wide = {r for _, r, a, b in runs if b - a >= width}
    depth = int(np.ceil(width))
    for si, r, a, b in runs:
        if r in wide:
            continue
        lab, out = sides[si]
        cols, gone = np.zeros(lab.shape[1], bool), []
        cols[a:b] = True
        for y in range(min(depth, lab.shape[0])):
            mine = lab[y] == r
            # The stretches of this row that are r and touch the row before's.
            edges = np.flatnonzero(np.diff(np.r_[0, mine.astype(np.int8), 0]))
            now = np.zeros_like(cols)
            for s, e in zip(edges[::2], edges[1::2]):
                if cols[s:e].any():
                    now[s:e] = True
            if not now.any() or now.sum() >= width:
                break
            gone.append((y, now))
            cols = now
        if not gone:
            continue
        mask = np.zeros(lab.shape, bool)
        for y, now in gone:
            mask[y, now] = True
        # The colour round the cut-off piece: the commonest one next to it that isn't r's.
        ring = np.zeros_like(mask)
        ring[1:] |= mask[:-1]; ring[:-1] |= mask[1:]; ring[:, 1:] |= mask[:, :-1]; ring[:, :-1] |= mask[:, 1:]
        ring &= ~mask & (lab != r)
        if not ring.any():
            continue
        vals, counts = np.unique(out[ring], return_counts=True)
        out[mask] = vals[np.argmax(counts)]
    return fix_diagonals(c)
