"""Benchmark against official LDraw tile patterns.

Each official pattern's top-face geometry is rasterised to an anti-aliased
RGBA texture (colour 16 transparent), converted back with tex2ldraw, and the
two colour maps are compared pixel by pixel.

    python -m bench.official --limit 50
    python -m bench.official --prims     # round shapes as disc / ring primitives

faces_ours counts the lines written: a primitive is one line.
"""
from __future__ import annotations

import argparse
import glob
import os
import statistics as st
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from tex2ldraw.colors import DEFAULT_LDRAW_DIR, load_ldconfig
from tex2ldraw.pipeline import Options, convert

SEARCH = ["parts", os.path.join("parts", "s"), "p"]


def _find(lib: str, name: str) -> str | None:
    name = name.replace("\\", os.sep).lower()
    for d in [""] + SEARCH:
        p = os.path.join(lib, d, name)
        if os.path.isfile(p):
            return p
    return None


def top_faces(lib: str, path: str, m=np.eye(4), color=16, depth=0, out=None):
    """All type 3/4 faces lying on y=0 (the tile top), in part coordinates."""
    out = [] if out is None else out
    if depth > 8:
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            t = line.split()
            if not t or t[0] not in ("1", "3", "4"):
                continue
            c = int(t[1]) if t[1].isdigit() else 16
            c = color if c == 16 else c
            if t[0] == "1":
                sub = _find(lib, " ".join(t[14:]))
                if sub is None:
                    continue
                v = list(map(float, t[2:14]))
                mm = np.array([[v[3], v[4], v[5], v[0]], [v[6], v[7], v[8], v[1]],
                               [v[9], v[10], v[11], v[2]], [0, 0, 0, 1]])
                top_faces(lib, sub, m @ mm, c, depth + 1, out)
            else:
                n = int(t[0])
                p = np.array(list(map(float, t[2:2 + 3 * n]))).reshape(n, 3)
                p = (m @ np.c_[p, np.ones(n)].T).T[:, :3]
                if np.all(np.abs(p[:, 1]) < 1e-3):
                    out.append((c, p))
    return out


def rasterize(faces, colors, W, H, codes_only=False, ss=4):
    """Draw faces in tile-top image space: x = X+20, y = 10-Z (1x2 tile)."""
    if codes_only:
        im = Image.new("I", (W, H), 16)
    else:
        im = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    k = 1 if codes_only else ss
    for c, p in faces:
        pts = [((x + 20) / 40 * W * k, (10 - z) / 20 * H * k) for x, _, z in p]
        if codes_only:
            d.polygon(pts, fill=int(c))
        elif c != 16 and c in colors:
            d.polygon(pts, fill=colors[c].rgb + (255,))
    if codes_only:
        return np.asarray(im)
    return im.resize((W, H), Image.LANCZOS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=DEFAULT_LDRAW_DIR)
    ap.add_argument("--pattern", default="3069bp*.dat")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--size", type=int, default=512, help="texture width px (height is half)")
    ap.add_argument("--tol", type=float, default=0.5)
    ap.add_argument("--prims", action="store_true", help="Options.primitives: discs and rings as primitives")
    a = ap.parse_args(argv)
    colors = load_ldconfig(os.path.join(a.lib, "LDConfig.ldr"))
    files = sorted(glob.glob(os.path.join(a.lib, "parts", a.pattern)))
    if a.limit:
        files = files[:a.limit]
    W, H = a.size, a.size // 2
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            gt = top_faces(a.lib, f)
            if not gt:
                continue
            png = os.path.join(tmp, "t.png")
            rasterize(gt, colors, W, H).save(png)
            res = convert(png, Options(tol=a.tol, primitives=a.prims))
            ours = [(c, np.c_[p[:, 0] / res.work_w * 40 - 20, np.zeros(len(p)), 10 - p[:, 1] / res.work_h * 20])
                    for c, p in res.faces]
            g = rasterize(gt, colors, W, H, codes_only=True)
            o = rasterize(ours, colors, W, H, codes_only=True)
            colored = g != 16
            rows.append({"part": os.path.basename(f), "agree": float((g == o).mean() * 100),
                         "print_agree": float((g == o)[colored].mean() * 100) if colored.any() else 100.0,
                         "faces_official": len(gt), "prims": len(res.prims),
                         "faces_ours": len(res.faces) - sum(len(q.faces) for q in res.prims) + len(res.prims)})
            r = rows[-1]
            print(f"{r['part']:<16} pixels {r['agree']:6.2f}%  print {r['print_agree']:6.2f}%  "
                  f"faces {r['faces_ours']:>5} vs {r['faces_official']:>5}"
                  + (f"  prims {r['prims']}" if a.prims else ""), flush=True)
    print(f"\n{len(rows)} patterns: median pixel agreement {st.median(r['agree'] for r in rows):.2f}%, "
          f"median print-area agreement {st.median(r['print_agree'] for r in rows):.2f}%, "
          f"face ratio ours/official {st.median(r['faces_ours'] / r['faces_official'] for r in rows):.2f}, "
          f"lines {sum(r['faces_ours'] for r in rows)}, primitives {sum(r['prims'] for r in rows)} "
          f"in {sum(1 for r in rows if r['prims'])} patterns")


if __name__ == "__main__":
    main()
