"""Match official patterns to textures by colour (Lab) inside the face outline."""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from PIL import Image, ImageDraw

from bench.official import _find
from bench.surface_fit import faces
from tex2ldraw.colors import DEFAULT_LDRAW_DIR, load_ldconfig, srgb_to_lab

N = 32


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", default=os.environ.get("TEX2LDRAW_TEXTURES", ""))
    ap.add_argument("--design", default="11003814")
    ap.add_argument("--face", default="Front")
    ap.add_argument("--pattern", default="973p*.dat")
    ap.add_argument("--face-z", type=float, default=-10)
    ap.add_argument("--box", default="-19,19,0,32")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args(argv)
    x0, x1, y0, y1 = map(float, a.box.split(","))
    cols = load_ldconfig()
    lib = DEFAULT_LDRAW_DIR
    names = [f for f in sorted(os.listdir(a.textures)) if f"_{a.design}_" in f and f"_{a.face}_" in f]
    tex = []
    for f in names:
        im = Image.open(os.path.join(a.textures, f)).convert("RGBA").resize((N, N), Image.BOX)
        arr = np.asarray(im).astype(np.float64)
        tex.append(np.concatenate([srgb_to_lab(arr[..., :3]), arr[..., 3:] / 255 * 100], -1))
    tex = np.stack(tex)  # (T, N, N, 4): Lab + opacity
    print(len(names), "textures")
    res = []
    for f in sorted(glob.glob(os.path.join(lib, "parts", a.pattern))):
        img = Image.new("RGBA", (N * 4, N * 4), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        inside = Image.new("L", (N * 4, N * 4), 0)
        di = ImageDraw.Draw(inside)
        n = 0
        for c, p in faces(lib, f):
            if np.all(np.abs(p[:, 2] - a.face_z) < 0.05):
                poly = [((x - x0) / (x1 - x0) * N * 4, (y - y0) / (y1 - y0) * N * 4) for x, y, _ in p]
                di.polygon(poly, fill=255)
                if c != 16 and c in cols:
                    d.polygon(poly, fill=cols[c].rgb + (255,)); n += 1
        if n < 3:
            continue
        arr = np.asarray(img.resize((N, N), Image.BOX)).astype(np.float64)
        m = np.asarray(inside.resize((N, N), Image.BOX)) > 200
        ref = np.concatenate([srgb_to_lab(arr[..., :3]), arr[..., 3:] / 255 * 100], -1)
        # Lab only counts where both are printed; opacity mismatch counts everywhere.
        both = (ref[..., 3] > 50) & (tex[..., 3] > 50) & m
        dlab = np.linalg.norm(tex[..., :3] - ref[..., :3], axis=-1)
        dop = np.abs(tex[..., 3] - ref[..., 3])
        score = (np.where(both, dlab, 0).sum((1, 2)) + np.where(m, dop, 0).sum((1, 2)) * 0.5) / m.sum()
        i = int(score.argmin())
        res.append((float(score[i]), os.path.basename(f), names[i]))
    res.sort()
    for s, p, t in res[:a.top]:
        print(f"{s:6.2f}  {p:<16} {t}")


if __name__ == "__main__":
    main()
