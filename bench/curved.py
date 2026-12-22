"""Round-trip benchmark on official torso (973p*) and head (3626cp*) fronts.

Each official pattern's printed front is rasterised into texture space with
the same projection the converter assumes, converted back with the surface,
and our 3D faces are projected into texture space again. Comparing the two
colour maps checks vectorising, clipping, facet cutting and 3D placement.

    python -m bench.curved --kind head --limit 40
"""
from __future__ import annotations

import argparse
import glob
import os
import statistics as st
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from bench.surface_fit import faces
from tex2ldraw.colors import DEFAULT_LDRAW_DIR, load_ldconfig
from tex2ldraw.pipeline import Options, convert
from tex2ldraw.surfaces import SURFACES, HeadMapping

S = 512
HM = HeadMapping()


def project(kind, p):
    """LDraw points -> 512 px texture coords for the front side."""
    if kind == "torso":
        return np.c_[(p[:, 0] + 19) / 38 * S, p[:, 1] / 32 * S]
    return np.c_[HM.cu + HM.su * p[:, 0], HM.cv + HM.sv * p[:, 1]]


def on_front(kind, p):
    if kind == "torso":
        return np.all(np.abs(p[:, 2] + 10) < 0.05)
    r = np.hypot(p[:, 0], p[:, 2])
    return np.all(p[:, 2] < 1e-3) and np.all(r > 7.9) and np.all(r < 13.05) and np.all((p[:, 1] > -0.01) & (p[:, 1] < 21.01))


def raster(polys, colors, codes_only, ss=4):
    im = Image.new("I" if codes_only else "RGBA", (S * (1 if codes_only else ss),) * 2, 16 if codes_only else (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    k = 1 if codes_only else ss
    for c, px in polys:
        pts = [(x * k, y * k) for x, y in px]
        if codes_only:
            d.polygon(pts, fill=int(c))
        elif c != 16 and c in colors:
            d.polygon(pts, fill=colors[c].rgb + (255,))
    return np.asarray(im) if codes_only else im.resize((S, S), Image.LANCZOS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["torso", "head"], default="torso")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    lib = DEFAULT_LDRAW_DIR
    colors = load_ldconfig()
    pattern = "973p*.dat" if a.kind == "torso" else "3626cp*.dat"
    files = sorted(glob.glob(os.path.join(lib, "parts", pattern)))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            gt = [(c, project(a.kind, p)) for c, p in faces(lib, f) if on_front(a.kind, p)]
            printed = [g for g in gt if g[0] != 16]
            if len(printed) < 3:
                continue
            png = os.path.join(tmp, "t.png")
            raster(gt, colors, False).save(png)
            res = convert(png, Options(), SURFACES[f"{a.kind}-front"]())
            cells = res.surface.cells
            ours = [(c, project(a.kind, cells[ci].map(p))) for c, p, ci in res.faces]
            g = raster(gt, colors, True)
            o = raster(ours, colors, True)
            dom = raster([(1, project(a.kind, cells[ci].map(p))) for _, p, ci in res.faces], colors, True) == 1
            m = dom & (g != 16) | dom & (o != 16)
            rows.append((os.path.basename(f), float((g == o)[dom].mean() * 100), float((g == o)[m].mean() * 100) if m.any() else 100.0))
            if a.limit and len(rows) >= a.limit:
                break
    rows.sort(key=lambda r: r[1])
    for r in rows[:6]:
        print(f"worst  {r[0]:<18} surface {r[1]:6.2f}%  print {r[2]:6.2f}%")
    print(f"\n{len(rows)} {a.kind} patterns: median surface agreement {st.median(r[1] for r in rows):.2f}%, "
          f"median print-area agreement {st.median(r[2] for r in rows):.2f}%")


if __name__ == "__main__":
    main()
