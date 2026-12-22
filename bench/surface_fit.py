"""Find which textures correspond to official patterned parts, to pin down mappings.

Renders each official pattern's printed area (anything not colour 16) on one
planar face into a small mask, compares it with every texture's alpha mask,
and reports the best matches with their overlap (IoU).

    python -m bench.surface_fit --design 11003814 --pattern "973p*.dat" --face-z -10
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from PIL import Image, ImageDraw

from bench.official import _find
from tex2ldraw.colors import DEFAULT_LDRAW_DIR

N = 64


def faces(lib, path, m=np.eye(4), color=16, depth=0, out=None):
    out = [] if out is None else out
    if depth > 8:
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.split()
        if not t or t[0] not in ("1", "3", "4"):
            continue
        c = int(t[1]) if t[1].isdigit() else 16
        c = color if c == 16 else c
        if t[0] == "1":
            sub = _find(lib, " ".join(t[14:]))
            if sub:
                v = list(map(float, t[2:14]))
                mm = np.array([[v[3], v[4], v[5], v[0]], [v[6], v[7], v[8], v[1]], [v[9], v[10], v[11], v[2]], [0, 0, 0, 1]])
                faces(lib, sub, m @ mm, c, depth + 1, out)
        else:
            n = int(t[0])
            p = np.array(list(map(float, t[2:2 + 3 * n]))).reshape(n, 3)
            out.append((c, (m @ np.c_[p, np.ones(n)].T).T[:, :3]))
    return out


def front_mask(fs, z, box):
    x0, x1, y0, y1 = box
    im = Image.new("L", (N * 4, N * 4), 0)
    d = ImageDraw.Draw(im)
    for c, p in fs:
        if c != 16 and np.all(np.abs(p[:, 2] - z) < 0.05):
            d.polygon([((x - x0) / (x1 - x0) * N * 4, (y - y0) / (y1 - y0) * N * 4) for x, y, _ in p], fill=255)
    return np.asarray(im.resize((N, N), Image.BOX)) > 127


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=DEFAULT_LDRAW_DIR)
    ap.add_argument("--textures", default=os.environ.get("TEX2LDRAW_TEXTURES", ""))
    ap.add_argument("--design", default="11003814")
    ap.add_argument("--face", default="Front")
    ap.add_argument("--pattern", default="973p*.dat")
    ap.add_argument("--face-z", type=float, default=-10)
    ap.add_argument("--box", default="-19,19,0,32", help="x0,x1,y0,y1 the texture is assumed to cover")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args(argv)
    box = tuple(map(float, a.box.split(",")))

    names = [f for f in sorted(os.listdir(a.textures)) if f"_{a.design}_" in f and f"_{a.face}_" in f]
    tex = np.stack([np.asarray(Image.open(os.path.join(a.textures, f)).convert("RGBA").getchannel("A")
                               .resize((N, N), Image.BOX)) > 127 for f in names])
    tex_flat = tex.reshape(len(names), -1).astype(np.float32)
    print(f"{len(names)} textures loaded")
    best = []
    for f in sorted(glob.glob(os.path.join(a.lib, "parts", a.pattern))):
        m = front_mask(faces(a.lib, f), a.face_z, box)
        if m.sum() < 40:
            continue
        mf = m.reshape(-1).astype(np.float32)
        inter = tex_flat @ mf
        union = tex_flat.sum(1) + mf.sum() - inter
        iou = inter / np.maximum(union, 1)
        i = int(iou.argmax())
        best.append((float(iou[i]), os.path.basename(f), names[i]))
    best.sort(reverse=True)
    for s, p, t in best[:a.top]:
        print(f"{s:.3f}  {p:<16} {t}")


if __name__ == "__main__":
    main()
