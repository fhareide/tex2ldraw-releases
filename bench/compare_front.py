"""Render an official part's face colours next to a texture (assumed box mapping)."""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from bench.official import _find
from bench.surface_fit import faces
from tex2ldraw.colors import DEFAULT_LDRAW_DIR, load_ldconfig

part, tex, out = sys.argv[1:4]
z = float(sys.argv[4]) if len(sys.argv) > 4 else -10
x0, x1, y0, y1 = map(float, (sys.argv[5] if len(sys.argv) > 5 else "-19,19,0,32").split(","))
cols = load_ldconfig()
S = 512
im = Image.new("RGB", (S, S), (255, 0, 255))
d = ImageDraw.Draw(im)
for c, p in faces(DEFAULT_LDRAW_DIR, _find(DEFAULT_LDRAW_DIR, part)):
    if np.all(np.abs(p[:, 2] - z) < 0.05):
        rgb = (230, 230, 230) if c == 16 else cols[c].rgb if c in cols else (255, 0, 255)
        d.polygon([((x - x0) / (x1 - x0) * S, (y - y0) / (y1 - y0) * S) for x, y, _ in p], fill=rgb)
t = Image.open(tex).convert("RGBA").resize((S, S))
bg = Image.new("RGBA", (S, S), (230, 230, 230, 255))
t = Image.alpha_composite(bg, t).convert("RGB")
o = Image.new("RGB", (S * 2 + 8, S), (255, 0, 255))
o.paste(im, (0, 0)); o.paste(t, (S + 8, 0))
o.save(out)
