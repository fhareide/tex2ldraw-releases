"""Finer search of the planar head mapping (see bench.head_fit)."""
import glob
import itertools
import os

import numpy as np

from bench.head_fit import load_textures, printed_faces, score
from tex2ldraw.colors import DEFAULT_LDRAW_DIR

names, tex = load_textures()
pats = [p for p in (printed_faces(f) for f in sorted(glob.glob(os.path.join(DEFAULT_LDRAW_DIR, "parts", "3626cp*.dat")))) if p]
res = []
for su, sv, cv in itertools.product(np.arange(13.0, 15.6, 0.5), np.arange(16, 23, 1.0), np.arange(55, 100, 7.5)):
    s, _ = score(pats, tex, "planar", su, sv, cv)
    res.append((round(s, 4), su, sv, cv))
res.sort(reverse=True)
for r in res[:10]:
    print(r)
