"""Calibrate how head textures wrap the cylinder, using official head patterns.

Model: texture u = cu + su * f(x, z), v = cv + sv * y, where f is either the
straight-on projection (x) or the unrolled arc length (13 * angle). For each
candidate mapping, every official pattern's printed area is rendered into
texture space and matched against all texture alpha masks; the score is the
mean best IoU over patterns with distinctive (not tiny, not full) prints.
"""
from __future__ import annotations

import glob
import itertools
import os

import numpy as np
from PIL import Image, ImageDraw

from bench.surface_fit import faces
from tex2ldraw.colors import DEFAULT_LDRAW_DIR

TEX = os.environ.get("TEX2LDRAW_TEXTURES", "")
N = 64
R = 13.0


def load_textures():
    names = [f for f in sorted(os.listdir(TEX)) if "_11003626_2DP_Front" in f]
    m = np.stack([np.asarray(Image.open(os.path.join(TEX, f)).convert("RGBA").getchannel("A")
                             .resize((N, N), Image.BOX)) > 127 for f in names])
    return names, m.reshape(len(names), -1).astype(np.float32)


def printed_faces(path):
    out = []
    for c, p in faces(DEFAULT_LDRAW_DIR, path):
        if c == 16 or np.any(p[:, 2] > 0.01):   # front half only
            continue
        out.append(p)
    return out


def render(fs, model, su, sv, cv, cu=256.0):
    im = Image.new("L", (N * 4, N * 4), 0)
    d = ImageDraw.Draw(im)
    k = N * 4 / 512
    for p in fs:
        if model == "planar":
            u = p[:, 0]
        else:
            u = R * np.arctan2(p[:, 0], -p[:, 2])
        d.polygon([((cu + su * a) * k, (cv + sv * b) * k) for a, b in zip(u, p[:, 1])], fill=255)
    return (np.asarray(im.resize((N, N), Image.BOX)) > 127).reshape(-1).astype(np.float32)


def score(pats, tex, model, su, sv, cv):
    tsum = tex.sum(1)
    best = []
    for fs in pats:
        m = render(fs, model, su, sv, cv)
        if m.sum() < 30:
            continue
        inter = tex @ m
        best.append(float((inter / np.maximum(tsum + m.sum() - inter, 1)).max()))
    return float(np.mean(best)), best


def main():
    names, tex = load_textures()
    pats = [printed_faces(f) for f in sorted(glob.glob(os.path.join(DEFAULT_LDRAW_DIR, "parts", "3626cp*.dat")))]
    pats = [p for p in pats if p]
    print(len(names), "textures,", len(pats), "official patterns")
    results = []
    for model in ("planar", "arc"):
        base_su = 354 / 26 if model == "planar" else 354 / (R * np.pi)
        for su_f, sv, cv in itertools.product((0.85, 0.95, 1.05, 1.15, 1.25), (12, 14, 16, 18), (60, 75, 90, 105)):
            s, _ = score(pats, tex, model, base_su * su_f, sv, cv)
            results.append((s, model, round(base_su * su_f, 2), sv, cv))
        print(model, "best", max(r for r in results if r[1] == model))
    results.sort(reverse=True)
    for r in results[:8]:
        print(r)


if __name__ == "__main__":
    main()
