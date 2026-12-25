import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union

from tex2ldraw.colors import load_ldconfig
from tex2ldraw.pipeline import Options, convert
from tex2ldraw.score import mesh_check
import os

from tex2ldraw.geomdump import DEFAULT_GEOMDUMP
from tex2ldraw.ldraw_lib import find_file, flatten_text
from tex2ldraw.surfaces import HEAD_R, PROJECTIONS, SURFACES, head_base, head_lines, surface_for

HAVE_DUMP = os.path.isfile(os.path.join(DEFAULT_GEOMDUMP, "OBJ", "3626.obj"))
UV_NAMES = {"head-front": "1_0_VME_11003626_2DP_Front_1.png", "head-back": "1_0_VME_11003626_2DP_Back_1.png",
            "torso-front": "1_0_VME_11003814_2DP_Front_1.png", "torso-back": "1_0_VME_11003814_2DP_Back_2.png"}
CASES = [(n, proj) for proj in PROJECTIONS for n in sorted(SURFACES) if n.split("-")[0] in ("head", "torso")]

COLORS = load_ldconfig()


def _texture(path, size=512):
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, code in enumerate((4, 1, 0, 14)):
        x = 60 + i * 100
        d.ellipse([x, 120 + 40 * i, x + 120, 260 + 40 * i], fill=COLORS[code].rgb + (255,))
    d.rectangle([0, 470, size, 512], fill=COLORS[2].rgb + (255,))  # crosses the whole width
    im.save(path)


@pytest.fixture(scope="module", params=CASES, ids=[f"{n}-{proj}" for n, proj in CASES])
def converted(request, tmp_path_factory):
    name, proj = request.param
    if proj == "geomdump" and not HAVE_DUMP:
        pytest.skip("GeomDump not available")
    # Named like a real texture so a GeomDump refit finds its mesh object.
    p = str(tmp_path_factory.mktemp("s") / UV_NAMES[name])
    _texture(p)
    surface = surface_for(name, p, projection=proj)
    if proj == "geomdump":
        assert surface.mapping.startswith("Original geom")
    return name, convert(p, Options(), surface)


def test_stored_lego_projection_matches_geomdump():
    if not HAVE_DUMP:
        pytest.skip("GeomDump not available")
    from tex2ldraw.surfaces import LEGO_HEAD, LEGO_TORSO, _fitted
    for side, obj in (("front", "VME_11003626_2DP_Front_1"), ("back", "VME_11003626_2DP_Back_1")):
        m, _ = _fitted(f"head-{side}", "3626", obj, DEFAULT_GEOMDUMP)
        assert abs(m.su - LEGO_HEAD.su) < 0.05 and abs(m.sv - LEGO_HEAD.sv) < 0.05
        assert abs(m.cu - LEGO_HEAD.cu) < 0.5 and abs(m.cv - LEGO_HEAD.cv) < 0.5
    for side, obj in (("front", "VME_11003814_2DP_Front_1"), ("back", "VME_11003814_2DP_Back_2")):
        M, _ = _fitted(f"torso-{side}", "3814", obj, DEFAULT_GEOMDUMP)
        assert np.abs(M - LEGO_TORSO[side]).max() < 0.01


def _xyz(res):
    for code, pts, cell in res.faces:
        yield code, res.surface.cells[cell].map(pts)


def test_watertight_in_texture_space(converted):
    _, res = converted
    domain = unary_union([Polygon(c.poly).buffer(0) for c in res.surface.cells])
    m = mesh_check(res.faces, res.work_w, res.work_h, domain=domain)
    assert m["open_edges"] == 0 and m["overused_edges"] == 0
    assert m["area_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_faces_on_part_surface_and_facing_out(converted):
    name, res = converted
    kind, side = name.split("-")
    for _, p in _xyz(res):
        n = -np.cross(p[1] - p[0], p[2] - p[0])  # CW winding: outward normal is -(e1 x e2)
        c = p.mean(0)
        if kind == "torso":
            assert np.allclose(p[:, 2], -10 if side == "front" else 10, atol=1e-6)
            outward = np.array([0, 0, -1 if side == "front" else 1])
        else:
            r = np.hypot(p[:, 0], p[:, 2])
            assert np.all(r <= HEAD_R + 1e-6) and np.all(r >= 8 - 1e-6)
            assert np.all((p[:, 2] <= 1e-6) if side == "front" else (p[:, 2] >= -1e-6))
            outward = np.array([c[0], 0, c[2]])
            if c[1] < 4 or c[1] > 17:  # rims also face up / down
                outward = outward + np.array([0, -1 if c[1] < 4 else 1, 0]) * 5
        assert n @ outward > 0, f"face at {c} faces inward"


def test_quads_are_planar(converted):
    _, res = converted
    for _, p in _xyz(res):
        if len(p) == 4:
            n = np.cross(p[1] - p[0], p[2] - p[0])
            assert abs(n @ (p[3] - p[0])) / (np.linalg.norm(n) + 1e-12) < 1e-6


@pytest.mark.parametrize("proj", PROJECTIONS)
def test_head_cells_are_quads(proj, tmp_path):
    """One cell per 22.5 degree facet and ring row, mapped piecewise where it must be, so a cell
    no print touches is one quad, not two triangles."""
    if proj == "geomdump" and not HAVE_DUMP:
        pytest.skip("GeomDump not available")
    p = str(tmp_path / UV_NAMES["head-front"])
    _texture(p)
    surface = surface_for("head-front", p, projection=proj)
    assert len(surface.cells) == 8 * 9 and all(len(c.poly) == 4 for c in surface.cells)
    res = convert(p, Options(), surface)
    printed = {f[2] for f in res.faces if f[0] != 16}
    plain = [f for f in res.faces if f[2] not in printed]
    assert plain and all(len(f[1]) == 4 for f in plain)
    assert len(plain) == len({f[2] for f in plain})


def test_written_part_is_ccw_and_faces_out(converted):
    """The .dat says BFC CERTIFY CCW, and read back its faces still face out of the part."""
    from tex2ldraw.ldraw_lib import flatten_text
    from tex2ldraw.ldraw_out import face_lines, part_text
    name, res = converted
    kind, side = name.split("-")
    cells = res.surface.cells
    text, _ = part_text([("Print", face_lines(res.faces, lambda p, c: cells[c].map(p)))], title="t", name="t.dat",
                        cond_lines=False)
    assert "0 BFC CERTIFY CCW" in text.splitlines()
    flat = flatten_text(text)
    assert len(flat.tris) and np.all(flat.tri_winding == 1)
    for p in flat.tris:
        n = np.cross(p[1] - p[0], p[2] - p[0])  # CCW winding: outward normal is e1 x e2
        c = p.mean(0)
        outward = np.array([0, 0, -1 if side == "front" else 1]) if kind == "torso" else np.array([c[0], 0, c[2]])
        if kind == "head" and (c[1] < 4 or c[1] > 17):
            outward = outward + np.array([0, -1 if c[1] < 4 else 1, 0]) * 5
        assert n @ outward > 0, f"face at {c} faces inward"


def test_merge_flat_ring_round_a_hole():
    # Four flat cells round a hole (a stud's rim): merged whole they would have a hole and were all
    # kept apart, cuts and all; now they merge as far as they can without closing the ring.
    from tex2ldraw.surfaces import Cell, merge_flat
    A = np.array([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 5.0]])
    sq = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    ring = [sq(0, 0, 30, 10), sq(20, 10, 30, 30), sq(0, 20, 20, 30), sq(0, 10, 10, 20)]
    out = merge_flat([Cell(p, A) for p in ring])
    assert len(out) == 2


def test_a_fit_never_replaces_the_hand_made_torso_and_head():
    # Issue #8: fitting design 3814 (a family lookup did) replaced torso-front/back, so saving the
    # torso the page still knew raised a bare StopIteration.
    from tex2ldraw import autoparts
    from tex2ldraw.surfaces import CURVED_PARTS, HAND_MADE, part_for_surface
    before = {d: CURVED_PARTS[d] for d in HAND_MADE}
    for d in HAND_MADE:
        assert autoparts.ensure(d, {}) is None
    assert {d: CURVED_PARTS[d] for d in HAND_MADE} == before
    assert part_for_surface("torso-front") == "973" and part_for_surface("head-back") == "3626c"
    with pytest.raises(ValueError, match="no part has the surface"):
        part_for_surface("nothing-front")


def test_head_types_use_their_own_subparts():
    # releases #34: the head types differ only in their stud; each print goes on its type's subpart
    from tex2ldraw.surfaces import base_lines
    sub = lambda lines: [l.split()[-1] for l in lines]
    assert sub(base_lines("3626c", {"front"})) == [r"s\3626cs01.dat"]                  # with the back
    assert sub(base_lines("3626c", {"front", "back"}, head_type="3626c")) == [r"s\3626cs02.dat"]
    assert sub(base_lines("3626c", {"front"}, head_type="28621")) == [r"s\28621s01.dat", r"s\3626bs04.dat"]
    assert sub(base_lines("3626c", {"front", "back"}, head_type="28621")) == [r"s\28621s01.dat"]
    assert sub(base_lines("3626c", {"front"}, head_type="3626b")) == [r"s\3626bs02.dat", r"s\3626bs04.dat"]
    assert sub(base_lines("3626c", {"front"}, head_type="3626a")) == [r"s\3626as01.dat"]
    assert sub(base_lines("3626c", {"back"}, head_type="28621"))[0] == r"s\28621s01.dat"  # and the plain front
    with pytest.raises(ValueError):
        base_lines("3626c", {"back"}, head_type="3626a")  # its only subpart has the back of the head


@pytest.mark.skipif(not find_file("3626c.dat"), reason="needs the LDraw library")
@pytest.mark.parametrize("sides,pieces", [
    ({"front"}, []), ({"front", "back"}, []),
    ({"front", "back"}, ["1 16 0 4 0 13 0 0 0 13 0 0 0 -13 1-8cyli.dat"])])
@pytest.mark.parametrize("kind", ["3626b", "3626c", "28621"])
def test_a_printed_head_has_the_plain_heads_conditional_lines_once(sides, pieces, kind):
    def ends(cond):
        return [tuple(sorted(tuple(np.round(p, 1) + 0.0) for p in line[:2])) for line in cond]
    rest = head_base(sides, kind) + pieces  # pieces: a plain area written as a primitive
    lines = head_lines(sides, rest)
    assert lines[0].startswith("0 // ") and all(line.startswith("5 24 ") for line in lines[1:])
    plain = set(ends(flatten_text(f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 {kind}.dat").cond))
    text = "\n".join(rest + lines)
    assert plain <= set(ends(flatten_text(text).cond))
    assert head_lines(sides, rest + lines) == []  # nothing left to add, so nothing twice
    if pieces:
        assert len(lines) < len(head_lines(sides, head_base(sides, kind)))


def test_a_plain_side_gets_no_lines_of_its_own():
    assert head_lines(set(), []) == []
