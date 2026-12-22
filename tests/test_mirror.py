"""Symmetric shared bases: the mesh made symmetric (mirror.py), prints mirrored (parts_split)."""
from collections import Counter

import numpy as np

from tex2ldraw import bases, mirror, parts_split
from tex2ldraw.geomdump import FaceMesh
from tex2ldraw.surfaces import Cell


def sphere(n_lon=16, n_lat=8, r=10.0, flip_right=True, wobble=0.05, seed=1):
    """A closed lat-long sphere, symmetric across x = 0 except that the x > 0 side has its quads
    split along the other diagonal and its points moved up to `wobble`. UVs: longitude, latitude."""
    rng = np.random.default_rng(seed)
    pts = {}
    for i in range(n_lat + 1):
        for j in range(n_lon):
            th, ph = np.pi * i / n_lat, 2 * np.pi * j / n_lon + np.pi / 2  # j = 0 on x = 0
            p = r * np.array([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
            if i in (0, n_lat):
                p = np.array([0.0, r * np.cos(th), 0.0])
            elif p[0] > 1e-6:
                p = p + rng.uniform(-wobble, wobble, 3)
            pts[(i, j)] = p
    uv = lambda i, j: np.array([j / n_lon, 1 - i / n_lat])
    tris, uvs = [], []
    for i in range(n_lat):
        for j in range(n_lon):
            a, b, c, d = (i, j), (i, (j + 1) % n_lon), (i + 1, (j + 1) % n_lon), (i + 1, j)
            ua, ub, uc, ud = uv(i, j), uv(i, j + 1), uv(i + 1, j + 1), uv(i + 1, j)
            right = (pts[a][0] + pts[b][0] + pts[c][0] + pts[d][0]) > 0
            quads = [(a, b, c, ua, ub, uc), (a, c, d, ua, uc, ud)] if not (right and flip_right) else \
                [(a, b, d, ua, ub, ud), (b, c, d, ub, uc, ud)]
            for p, q, s, u1, u2, u3 in quads:
                t = np.array([pts[p], pts[q], pts[s]])
                if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-9:
                    tris.append(t); uvs.append([u1, u2, u3])
    return np.array(tris), np.array(uvs)


def open_edges(tris):
    k = lambda p: tuple(np.round(p, 4))
    c = Counter(frozenset((k(t[a]), k(t[(a + 1) % 3]))) for t in tris for a in range(3))
    return sum(1 for v in c.values() if v == 1)


def test_nearly_symmetric_mesh_made_symmetric():
    tris, uvs = sphere()
    assert open_edges(tris) == 0
    r = mirror.symmetrize(tris, uvs, c=0.0, tol=0.2)
    assert r.zone.all() and abs(r.share - 1) < 1e-9
    assert open_edges(r.tris) == 0  # watertight
    half = np.flatnonzero(r.side == -1)
    m = r.tris[half][:, ::-1].copy()
    m[:, :, 0] *= -1
    assert np.abs(m - r.tris[r.partner[half]]).max() < 1e-9  # the other half is its exact mirror image
    assert (r.tris[half][:, :, 0] <= 1e-9).all()
    # mirrored triangles take the UVs of the triangle under them on their own side (u > 0.5 there)
    other = np.flatnonzero(r.side == 1)
    assert (r.uvs[other][:, :, 0].mean(1) > 0.45).all()


def test_too_far_and_kept_stay_as_they_are():
    tris, uvs = sphere(wobble=0.4)
    assert not mirror.symmetrize(tris, uvs, c=0.0, tol=0.1).zone.all()
    r = mirror.symmetrize(tris, uvs, c=0.0, tol=0.2)
    near = mirror.symmetrize(tris, uvs, c=0.0, tol=1.0)
    assert near.zone.mean() > r.zone.mean()
    kept = mirror.symmetrize(tris, uvs, c=0.0, tol=1.0, keep=[0, 1])
    assert not kept.zone[[0, 1]].any() and kept.zone.mean() < near.zone.mean()


def test_symmetric_base_pairs_patches(tmp_path):
    from PIL import Image
    tris, uvs = sphere()
    objs = {"Shell": FaceMesh(tris, uvs)}
    a = np.zeros((64, 64, 4), np.uint8)
    a[28:36, 13:19] = 255  # one side only (u near 0.25: x = -r)
    Image.fromarray(a).save(tmp_path / "p.png")
    prints = [{"texture": "p", "path": str(tmp_path / "p.png"), "place": None}]
    plain = bases.compute(objs, ["Shell"], prints)
    sym = bases.compute(objs, ["Shell"], prints, mirror={"on": True, "tol": 0.2, "plane": 0.0})
    assert len(plain["patches"]) == 1 and plain["patches"][0]["mirror"] is None
    assert len(sym["patches"]) == 2  # the area and its mirror image on the other side
    p0, p1 = sym["patches"]
    assert p0["mirror"] == p1["number"] and p1["mirror"] == p0["number"] and p0["tris"] == p1["tris"]


def _cells():
    """Two 10 px cells mirror images of each other across x = 0: px (0..10) -> x = px - 10, and
    px (20..30) -> x = 30 - px; y = py for both."""
    A = np.array([[1, 0, -10], [0, 1, 0], [0, 0, 0]], float)
    B = np.array([[-1, 0, 30], [0, 1, 0], [0, 0, 0]], float)
    sq = lambda x0: np.array([[x0, 0], [x0 + 10, 0], [x0 + 10, 10], [x0, 10]], float)
    return [Cell(sq(0), A), Cell(sq(20), B)]


def _face(code, x0, x1, cell):
    return (code, [(x0, 0), (x1, 0), (x1, 10), (x0, 10)], cell)


def test_mirror_score():
    cells = _cells()
    same = [_face(4, 0, 5, 0), _face(1, 5, 10, 0), _face(4, 20, 25, 1), _face(1, 25, 30, 1)]
    assert parts_split.mirror_score(same, cells, [0, 1], [2, 3], 0.0) > 0.99
    other = [_face(4, 0, 5, 0), _face(1, 5, 10, 0), _face(4, 20, 30, 1)]
    assert parts_split.mirror_score(other, cells, [0, 1], [2], 0.0) < 0.8


def test_mirrored_refs():
    tris, uvs = sphere(flip_right=False, wobble=0)
    objs = {"Shell": FaceMesh(tris, uvs)}
    patch = np.full(len(tris), -1)
    patch[:10], patch[10:20] = 0, 1
    regs = parts_split.regions(objs, ["Shell"], [], {"patch": {"Shell": patch.tolist()}})
    lines = ["3 4 0 0 0 1 0 0 0 1 1"]
    half = parts_split.build("9", "T", "9p1.dat", regs, [(0, 1, lines)], {}, None, [], mirrors={(0, 1): "half"}, plane=0.0)
    refs = [r for r in half.refs if r.startswith("1 ")]
    assert [r.split()[-1] for r in refs] == ["s\\9s01.dat", "s\\9p1s02.dat", "s\\9p1s02.dat", "s\\9s03.dat"]
    assert refs[2] == "1 16 0 0 0 -1 0 0 0 1 0 0 0 1 s\\9p1s02.dat"
    # a half drawn twice would draw its edge lines twice: the area's lines are in the part itself (issue #43)
    assert any(r.startswith(("2 ", "5 ")) for r in half.refs)
    assert not any(l.startswith(("2 ", "5 ")) for _, t in half.pattern for l in t.splitlines())
    pair = parts_split.build("9", "T", "9p1.dat", regs, [(0, 1, lines)], {}, None, [], mirrors={(0, 2): (0, 1)}, plane=10.0)
    assert pair.refs[2] == "1 16 20 0 0 -1 0 0 0 1 0 0 0 1 s\\9p1s02.dat"  # area 2 drawn as area 1's print mirrored
    assert [n for n, _ in pair.pattern] == ["s\\9p1s02.dat"]


def test_texture_px_across_the_part():
    tris, uvs = sphere(flip_right=False, wobble=0)
    # u = 0.25 is x = -r (longitude pi), its mirror image u = 0.75 is x = +r; the latitude stays
    out, side = mirror.map_px(tris, uvs, 0.0, [[64, 40], [70, 80]], (256, 256))
    assert side.tolist() == [-1, -1]
    assert np.abs(out - [[192, 40], [186, 80]]).max() < 2.5  # within a quad split along one diagonal on both sides
    # a placement is undone and done again: the scaled print maps onto the scaled print
    placed, _ = mirror.map_px(tris, uvs, 0.0, [[128 + (64 - 128) * 0.9, 128 + (40 - 128) * 0.9]], (256, 256), [0, 0, 90, 90])
    assert np.abs(placed[0] - [128 + (192 - 128) * 0.9, 128 + (40 - 128) * 0.9]).max() < 2.5


def test_forced_triangle_joins_the_zone():
    tris, uvs = sphere(wobble=0.4, seed=3)
    r = mirror.symmetrize(tris, uvs, c=0.0, tol=0.2)
    left = (tris[:, :, 0] < -1e-6).all(1)
    out = np.flatnonzero(left & ~r.zone)
    assert len(out)
    # clicked on one side only: its partners on the other side are paired with it too
    f = mirror.symmetrize(tris, uvs, c=0.0, tol=0.2, force=[int(out[0])])
    assert f.zone[out[0]] and f.zone.sum() > r.zone.sum()
    assert open_edges(f.tris) == 0
    # no further than force_tol
    assert not mirror.symmetrize(tris, uvs, c=0.0, tol=0.2, force=[int(out[0])], force_tol=0.01).zone[out[0]]
