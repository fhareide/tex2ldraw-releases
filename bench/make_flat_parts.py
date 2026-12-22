"""Write tex2ldraw/data/flat_parts.json: the LDraw parts with one flat face that takes a print.

    python -m bench.make_flat_parts

A part's face is where the library's own printed versions of it have their print (3754p01.dat for 3754.dat),
when at least SHARE of that print lies on one plane. Tiles, bricks, panels and slopes without printed versions
take the face their family is printed on: a tile's top, a brick's or panel's front, a slope's slope.
"""
from __future__ import annotations

import collections
import json
import os
import re
import zipfile
from multiprocessing import Pool

import numpy as np

from tex2ldraw import config, flatparts
from tex2ldraw.batch import TILES
from tex2ldraw.ldraw_lib import find_file, read_text
from tex2ldraw.partcut import _read

PRINTED = re.compile(r"^(\w+?)([pd])[0-9a-z]{2,4}\.dat$")   # p: printed, d: with a sticker
DECORATED = re.compile(r"\b(Pattern|Stickers?)\b")
FAMILY = re.compile(r"(Tile|Brick|Panel|Slope Brick)\s+\d")
SHARE = 0.7    # of the print on the face (and the one opposite, for a part printed on both sides)
FILLED = 0.3   # of the face's rectangle the part must fill
WHOLE = 0.9    # of the part's width and of its rectangle, for a part no printed version vouches for
SMALLEST = 8   # LDU, the rectangle's shorter side
SAMPLE = 4     # printed versions read per part
PLANES = 150   # looked at per part: a curved one has thousands, and none of them is its print face


def names() -> list[str]:
    d = config.ldraw_dir()
    if zipfile.is_zipfile(d):
        with zipfile.ZipFile(d) as z:
            return [n.split("/")[-1] for n in z.namelist() if re.search(r"(^|/)parts/[^/]+\.dat$", n)]
    return [n for n in os.listdir(os.path.join(d, "parts")) if n.endswith(".dat")]


def triangles(name: str) -> tuple[np.ndarray, np.ndarray]:
    """(colours, triangles) of a part, each triangle counter-clockwise from outside."""
    cols, out = [], []

    def walk(path, M, inv, col, depth):
        winding, items = _read(path)
        R, t = M[:3, :3], M[:3, 3]
        ccw = (winding == "CCW") ^ inv ^ (np.linalg.det(R) < 0)
        for kind, c, data, sub, invnext in items:
            c = col if c == 16 else c
            if kind == 1:
                p = find_file(sub)
                if p and depth < 32:
                    x, y, z, *r = data
                    walk(p, M @ np.array([[*r[:3], x], [*r[3:6], y], [*r[6:], z], [0, 0, 0, 1.0]]), inv ^ invnext, c, depth + 1)
            elif kind in (3, 4):
                q = data @ R.T + t
                q = q if ccw else q[::-1]
                for tri in ([q] if kind == 3 else [q[:3], q[[0, 2, 3]]]):
                    cols.append(c)
                    out.append(tri)
    walk(find_file(name), np.eye(4), False, 16, 0)
    return np.array(cols), np.array(out, float).reshape(-1, 3, 3)


def planes(tris: np.ndarray) -> list[tuple[float, np.ndarray, float]]:
    """[(area, normal, offset)] of the planes the triangles lie on, the largest first."""
    m = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    size = np.linalg.norm(m, axis=1)
    ok = size > 1e-6
    tris, m, size = tris[ok], m[ok] / size[ok][:, None], size[ok]
    off, out, left = (m * tris[:, 0]).sum(1), [], np.ones(len(tris), bool)
    while left.any() and len(out) < PLANES:
        i = int(np.argmax(np.where(left, size, 0)))
        on = left & (m @ m[i] > flatparts.AGREE) & (np.abs(off - off[i]) < flatparts.NEAR)
        out.append((float(size[on].sum() / 2), m[i], float(off[i])))
        left &= ~on
    return sorted(out, key=lambda x: -x[0])


def printed_face(versions: list[str]):
    """(normal, offset) most of the printed versions' print lies on, or None."""
    votes, count = [], 0
    for name in versions[:SAMPLE]:
        col, tris = triangles(name)
        if (col != 16).any():
            on = tris[col != 16]
            found = planes(on)
            total = np.linalg.norm(np.cross(on[:, 1] - on[:, 0], on[:, 2] - on[:, 0]), axis=1).sum() / 2
            votes += [(a / total, n, o) for a, n, o in found]
            count += 1
    if not votes:
        return None
    near = lambda n, o, m, q: n @ m > flatparts.AGREE and abs(o - q) < flatparts.NEAR  # noqa: E731
    share = lambda m, q: sum(a for a, n, o in votes if near(n, o, m, q))  # noqa: E731
    _, n, o = max(votes, key=lambda v: share(v[1], v[2]))
    both = share(n, o) + sum(a for a, m, _ in votes if m @ n < -flatparts.AGREE)
    return (n, o) if both >= SHARE * count else None


def family_face(title: str, found: list):
    """(normal, offset) of the face prints go on for the part's family, or None."""
    kind = FAMILY.match(title).group(1)
    if kind == "Slope Brick":
        want = [f for f in found if -0.98 < f[1][1] < -0.1]
    else:
        side = np.array([0, -1.0, 0]) if kind == "Tile" else np.array([0, 0, -1.0])
        want = [f for f in found if f[1] @ side > flatparts.AGREE]
    return want[0][1:] if want else None


def job(args) -> dict | None:
    part, versions = args
    title = " ".join(read_text(find_file(part + ".dat")).splitlines()[0][1:].split())
    if title[:1] in "~=_" or DECORATED.search(title) or not versions and not FAMILY.match(title):
        return None
    _, tris = triangles(part + ".dat")
    if not len(tris):
        return None
    known = printed_face(versions)
    got = known or (family_face(title, planes(tris)) if FAMILY.match(title) else None)
    if got is None:
        return None
    n, off = got
    on = tris[flatparts.on_face(tris, n, off)]
    if not len(on):
        return None
    _, n, off = planes(on)[0]   # the part's own plane: a sticker lies a little above it
    on = tris[flatparts.on_face(tris, n, off)]
    if not len(on):
        return None
    face = "Top" if n[1] < -0.95 else "Bottom" if n[1] > 0.95 else "Front"
    on = np.array(flatparts.cut_face(part, face, n, off).tris.get(face, []))   # as the app will cut it
    if not len(on):
        return None
    u, v = flatparts.axes(n)
    p = on.reshape(-1, 3)
    lo, hi = np.array([(p @ u).min(), (p @ v).min()]), np.array([(p @ u).max(), (p @ v).max()])
    w, h = hi - lo
    area = np.linalg.norm(np.cross(on[:, 1] - on[:, 0], on[:, 2] - on[:, 0]), axis=1).sum() / 2
    if min(w, h) < SMALLEST or area < FILLED * w * h or max(w, h) > 48 * 20:
        return None
    if known is None and (w < WHOLE * np.ptp(tris.reshape(-1, 3) @ u) or area < WHOLE * w * h):
        return None
    r = lambda a: [round(float(x), 4) + 0.0 for x in a]  # noqa: E731
    return {"part": part, "title": title, "face": face,
            "x": round(float(w) / 20, 3), "z": round(float(h) / 20, 3), "prints": len(versions),
            "origin": r(u * lo[0] + v * lo[1] + n * off), "u": r(u * w), "v": r(v * h)}


def main():
    have = set(names())
    versions = collections.defaultdict(list)
    for name in sorted(have):
        m = PRINTED.match(name)
        if m and m[1] + ".dat" in have:
            versions[m[1]].append(name)
    printed = {n for v in versions.values() for n in v}
    for v in versions.values():
        v.sort(key=lambda n: (PRINTED.match(n)[2] == "d", n))   # real prints say more than stickers
    skip = {t[0] for t in TILES.values()}
    todo = [(n[:-4], versions.get(n[:-4], [])) for n in sorted(have - printed) if re.fullmatch(r"\w+\.dat", n) and n[:-4] not in skip]
    with Pool(max(1, (os.cpu_count() or 2) // 2)) as pool:
        out = [p for p in pool.imap(job, todo, 32) if p]
    out.sort(key=lambda p: (-p["prints"], p["part"]))
    with open(flatparts.DATA, "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(p, separators=(",", ":")) for p in out) + "\n]\n")
    print(f"{len(out)} parts, {sum(p['prints'] > 0 for p in out)} of them with printed versions in the library")


if __name__ == "__main__":
    main()
