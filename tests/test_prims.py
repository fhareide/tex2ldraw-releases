import numpy as np
import pytest
from PIL import Image, ImageDraw

from tex2ldraw.colors import load_ldconfig
from tex2ldraw.ldraw_lib import find_file, flatten_text
from tex2ldraw.ldraw_out import FacePlacement, flat_part_groups, part_text
from tex2ldraw.pipeline import Options, convert
from tex2ldraw.score import mesh_check

COLORS = load_ldconfig()
pytestmark = pytest.mark.skipif(not find_file("4-4disc.dat"), reason="needs the LDraw library")


def _rgba(code):
    return COLORS[code].rgb + (255,)


def _draw(path, size=(256, 128), aa=4):
    """A disc, a ring 2 (radii 30 / 45) with a disc inside, a ring 1 + ring 4 (radii 8 / 20, ratio
    0.4 = 1/2 x 4/5) with a disc inside and an ellipse."""
    im = Image.new("RGBA", (size[0] * aa, size[1] * aa), _rgba(15))
    d = ImageDraw.Draw(im)

    def circle(cx, cy, rx, ry, code):
        d.ellipse([(cx - rx) * aa, (cy - ry) * aa, (cx + rx) * aa, (cy + ry) * aa], fill=_rgba(code))
    circle(40, 40, 25, 25, 4)              # plain disc
    circle(170, 64, 45, 45, 0)             # ring 2 ...
    circle(170, 64, 30, 30, 14)            # ... and the disc inside it
    circle(40, 100, 20, 20, 1)             # no stock ring: two stacked ones ...
    circle(40, 100, 8, 8, 15)              # ... and the disc inside
    circle(95, 30, 16, 8, 2)               # ellipse
    im.resize(size, Image.LANCZOS).save(path)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("prims") / "t.png")
    _draw(p)
    return convert(p, Options()), convert(p, Options(primitives=True))


def _text(res):
    groups, base = flat_part_groups(res.faces, FacePlacement.tile_top(2, 1), res.work_w, res.work_h,
                                    prims=res.prims)
    return part_text(groups, title="t", name="t.dat", base_lines=base)


def test_off_by_default(results):
    plain, _ = results
    assert plain.prims == []
    assert not [l for l in _text(plain)[0].splitlines() if l.startswith("1 ")]


def test_discs_rings_and_ellipse(results):
    _, res = results
    names = sorted((p.code, p.name.split("\\")[-1]) for p in res.prims)
    assert names == [(0, "4-4ring2.dat"), (1, "4-4ring1.dat"), (1, "4-4ring4.dat"), (2, "4-4disc.dat"),
                     (4, "4-4disc.dat"), (14, "4-4disc.dat"), (15, "4-4disc.dat")]
    text, n = _text(res)
    refs = [l.split() for l in text.splitlines() if l.startswith("1 ")]
    assert len(refs) == 7
    for r in refs:  # flat on the tile top, y axis the plane normal
        M = np.array(r[5:14], float).reshape(3, 3)
        assert float(r[3]) == 0 and abs(M[1, 1]) == 1
        assert M[0, 1] == M[1, 0] == M[1, 2] == M[2, 1] == 0
    ell = next(np.array(r[5:14], float).reshape(3, 3) for r in refs if r[1] == "2")
    assert abs(ell[0, 0]) == pytest.approx(2 * abs(ell[2, 2]), rel=0.05)  # 16 x 8 px on a 2 x 1 tile


def test_mesh_stays_watertight(results):
    _, res = results
    m = mesh_check(res.faces, res.work_w, res.work_h)
    assert m["open_edges"] == 0 and m["overused_edges"] == 0
    assert m["area_ratio"] == pytest.approx(1.0, abs=1e-9)


def test_fewer_lines(results):
    plain, res = results
    assert _text(res)[1] < _text(plain)[1]


def test_primitives_face_the_same_way(results):
    """Every triangle (the primitives' included) shows its front on the tile's top side."""
    _, res = results
    flat = flatten_text(_text(res)[0])
    t = flat.tris
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 1] * flat.tri_winding
    assert np.all(flat.tri_winding != 0)
    big = np.abs(n) > 1e-9
    assert np.all(np.sign(n[big]) == np.sign(n[big][0]))
    assert len(t) > len(res.faces) - sum(len(p.faces) for p in res.prims)  # the primitives' triangles are there


def test_prim_vertices_shared(results):
    """The neighbouring faces use the primitive's own vertices (no T-junctions at the outline)."""
    _, res = results
    p = next(p for p in res.prims if p.code == 4)
    t = 2 * np.pi * np.arange(16) / 16
    ring = p.c + np.c_[np.cos(t), np.sin(t)] @ p.A.T
    others = np.vstack([f[1] for f in res.faces if f[0] == 15])
    for v in ring:
        assert np.min(np.hypot(*(others - v).T)) < 1e-9


def test_cells(tmp_path):
    """On a surface, a disc inside one cell is a primitive (also when the cell's map mirrors);
    one crossing the cell's edge is not."""
    from tex2ldraw.surfaces import Cell, Surface
    p = str(tmp_path / "c.png")
    im = Image.new("RGBA", (1024, 512), _rgba(15))
    d = ImageDraw.Draw(im)
    d.ellipse([60 * 4, 40 * 4, 100 * 4, 80 * 4], fill=_rgba(4))      # inside the cell
    d.ellipse([130 * 4, 40 * 4, 170 * 4, 80 * 4], fill=_rgba(1))     # across its right edge (x = 150)
    im.resize((256, 128), Image.LANCZOS).save(p)
    affine = np.array([[-0.1, 0, 10], [0, 0, 0], [0, 0.1, 0]])     # mirrors x
    cell = Cell(np.array([[0, 0], [150, 0], [150, 128], [0, 128]], float), affine, flip=True)
    res = convert(p, Options(primitives=True), Surface("test", [cell], (256, 128)))
    assert [(q.code, q.name) for q in res.prims] == [(4, "4-4disc.dat")]
    from tex2ldraw.ldraw_out import face_lines
    cells = res.surface.cells
    lines = face_lines(res.faces, lambda pts, c: cells[c].map(pts), prims=res.prims)
    flat = flatten_text("0 BFC CERTIFY CW\n" + "\n".join(lines))
    t = flat.tris
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 1] * flat.tri_winding
    big = np.abs(n) > 1e-9
    assert np.all(np.sign(n[big]) == np.sign(n[big][0]))
    ref = next(l.split() for l in lines if l.startswith("1 "))
    centre = cells[0].map(res.prims[0].c[None])[0]
    assert np.allclose(np.array(ref[2:5], float), centre, atol=1e-3)
    M = np.array(ref[5:14], float).reshape(3, 3)
    assert abs(M[0, 0]) == pytest.approx(abs(M[2, 2]), rel=0.02)  # still round


RINGS = ["4-4ring2.dat", "4-4disc.dat", "4-4disc.dat", "4-4disc.dat", "4-4disc.dat"]
STACK = ["4-4ring1.dat", "4-4ring4.dat"]


@pytest.mark.parametrize("segs, names", [("8", ["8\\" + n for n in RINGS]),  # p\8 has no ring 1 or 4
                                         ("16", RINGS + STACK),
                                         ("48", ["48\\" + n for n in RINGS + STACK])])
def test_resolution(tmp_path, segs, names):
    """A fixed resolution uses that folder's primitives (p\\8, p, p\\48) only, rings included."""
    p = str(tmp_path / "r.png")
    _draw(p)
    res = convert(p, Options(primitives=True, prim_segments=segs))
    assert sorted(q.name for q in res.prims) == sorted(names)
    m = mesh_check(res.faces, res.work_w, res.work_h)
    assert m["open_edges"] == 0 and m["overused_edges"] == 0
    flat = flatten_text(_text(res)[0])
    assert len(flat.tris) > 0 and np.all(flat.tri_winding != 0)


def test_auto_low(tmp_path):
    """Auto 8/16: 8 segments for small dots, 16 for big shapes; a ring p\\8 lacks moves up to 16."""
    p = str(tmp_path / "s.png")
    im = Image.new("RGBA", (1024, 512), _rgba(15))
    d = ImageDraw.Draw(im)
    d.ellipse([20 * 4, 20 * 4, 30 * 4, 30 * 4], fill=_rgba(4))             # r 5: small
    d.ellipse([100 * 4, 14 * 4, 200 * 4, 114 * 4], fill=_rgba(1))          # r 50 ...
    d.ellipse([125 * 4, 39 * 4, 175 * 4, 89 * 4], fill=_rgba(14))          # ... r 25 inside: ring 1
    im.resize((256, 128), Image.LANCZOS).save(p)
    res = convert(p, Options(primitives=True, prim_segments="8/16"))
    assert sorted((q.code, q.name) for q in res.prims) == [(1, "4-4ring1.dat"), (4, "8\\4-4disc.dat"),
                                                          (14, "4-4disc.dat")]
    m = mesh_check(res.faces, res.work_w, res.work_h)
    assert m["open_edges"] == 0 and m["overused_edges"] == 0
