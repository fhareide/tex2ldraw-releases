"""Parts mapped with LEGO's decoration UVs (hips, legs, round tile, ...)."""
import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon
from PIL import Image, ImageDraw

from tex2ldraw import lego_parts
from tex2ldraw.colors import load_ldconfig
from tex2ldraw.ldraw_lib import find_file, flatten_part, flatten_text
from tex2ldraw.ldraw_out import face_lines, part_text
from tex2ldraw.pipeline import Options, convert, prepare_surface
from tex2ldraw.score import mesh_check
from tex2ldraw.surfaces import merge_flat, surface_for

COLORS = load_ldconfig()
FACES = [(s, f) for s in lego_parts.SPECS if s.part in lego_parts.stored() for f, _ in s.faces]


def _area(tris):
    return float(np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum() / 2)


def _texture(path, w=512, h=512):
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, code in enumerate((4, 1, 0, 14)):  # blobs all over, so every facet gets cut
        for j in range(4):
            x, y = 20 + i * 125, 20 + j * (h // 4)
            d.ellipse([x, y, x + 90, y + h // 6], fill=COLORS[code].rgb + (255,))
    im.save(path)


@pytest.fixture(scope="module", params=FACES, ids=[f"{s.kind}-{f.lower()}" for s, f in FACES])
def converted(request, tmp_path_factory):
    spec, face = request.param
    p = str(tmp_path_factory.mktemp("g") / "t.png")
    _texture(p, 512, 1024 if face == "Side" else 512)
    return spec, face, convert(p, Options(), surface_for(f"{spec.kind}-{face.lower()}"))


def test_stored_data_covers_every_spec():
    assert {s.part for s in lego_parts.SPECS} <= set(lego_parts.stored())
    for s in lego_parts.SPECS:
        for f, _ in s.faces:
            fd = lego_parts.stored()[s.part]["faces"][f]
            assert fd["cells"] and fd["coverage"] > 0.75, (s.part, f)  # Duplo torso: LDraw shape differs, 79%


def test_faces_cover_their_cells_and_face_out(converted):
    spec, face, res = converted
    cells = res.surface.cells
    stored = [np.array(c["normal"]) for c in lego_parts.stored()[spec.part]["faces"][face]["cells"]]
    # Coplanar cells come out merged (surfaces.merge_flat): a merged cell's normal is its first piece's.
    w, h = 512, 1024 if face == "Side" else 512
    plain = prepare_surface(surface_for(f"{spec.kind}-{face.lower()}"), w, h)[0].scaled(res.work_w, res.work_h).cells
    first = [c.pieces[0][1] if c.pieces else c.affine for c in cells]
    normals = [stored[next(k for k, o in enumerate(plain) if np.allclose(o.affine, A))] for A in first]
    got = np.zeros(len(cells))
    for _, pts, ci in res.faces:
        p = cells[ci].map(pts)
        got[ci] += _area(np.array([[p[0], p[k], p[k + 1]] for k in range(1, len(p) - 1)]))
        n = -np.cross(p[1] - p[0], p[2] - p[0])  # CW winding: outward normal is -(e1 x e2)
        assert n @ normals[ci] > 0, f"face on cell {ci} faces inward"
        # on the cell's facet, to the .dat precision (merge_flat joins cells up to plane_tol off one plane)
        assert np.abs((p - p.mean(0)) @ normals[ci]).max() < 1e-3
    # Cell area in px times the cell's LDU^2 per px^2 (cells can be non-convex).
    want = [sum(Polygon(q).area * np.linalg.norm(np.cross(A[:, 0], A[:, 1])) for q, A in (c.pieces or [(c.poly, c.affine)]))
            for c in cells]
    # rtol 1e-3: a subdivided part's merged cell maps a cut point on a border between its pieces
    # by one of them, and the pieces agree there to edge_tol (merge_flat)
    assert np.allclose(got, want, rtol=1e-3, atol=1e-4)


def test_flat_round_tile_is_one_cell(tmp_path):
    """98138's top is a fan of UV-fitted triangles from its centre; cutting along them gave
    fans of thin triangles and vertices nobody placed. Merged, every point maps as before."""
    plain = surface_for("roundtile-top")
    merged = merge_flat(plain.cells)
    assert len(plain.cells) > 1 and len(merged) == 1
    for c in plain.cells:
        assert np.abs(merged[0].map(c.poly) - c.map(c.poly)).max() < 1e-3  # shared corners: the fits agree to 1e-4
    p = str(tmp_path / "t.png")
    _texture(p)
    res = convert(p, Options(), plain)
    centre = np.array([256.0, 256.0]) * res.work_w / 512
    assert not any(np.abs(np.asarray(f[1]) - centre).max(1).min() < 1e-6 for f in res.faces)
    domain = shapely.unary_union([Polygon(c.poly).buffer(0) for c in res.surface.cells])
    m = mesh_check(res.faces, res.work_w, res.work_h, domain=domain)
    assert m["open_edges"] == 0 and m["overused_edges"] == 0


@pytest.mark.parametrize("spec", [s for s in lego_parts.SPECS if s.part in lego_parts.stored()], ids=lambda s: s.part)
def test_cut_part_keeps_the_whole_surface(spec):
    """Base plus printed (or plain) faces add up to the original part's surface."""
    full = _area(flatten_part(spec.part + ".dat").tris)
    names = [f.lower() for f, _ in spec.faces]
    for printed in [set(), set(names)] + ([{n} for n in names] if len(names) > 1 else []):
        groups = []
        for f, _ in spec.faces:
            if f.lower() in printed:
                surf = lego_parts.surface(spec.kind, f)
                cells = surf.cells
                faces = [(16, np.array(g.exterior.coords[:3]), i) for i, c in enumerate(cells)
                         for g in shapely.constrained_delaunay_triangles(Polygon(c.poly)).geoms]
                gaps = [ln for v in surf.extra.get("parent_fill", {}).values() for ln in v]  # subdivided parts
                groups.append((f, face_lines(faces, lambda p, i: cells[i].map(p)) + gaps))
        text, _ = part_text(groups, title="t", name="t.dat", base_lines=lego_parts.base_lines(spec.part, printed))
        assert _area(flatten_text(text).tris) == pytest.approx(full, rel=1e-4)


def test_subdivided_cells_merge_per_ldraw_triangle():
    """The 3 LDU sub-triangles of a subdivided part (arms, whole-part prints like 11575's)
    are one cell per LDraw triangle, mapped piecewise: regions are cut along the LDraw
    triangles only, not into a grid, and every corner still lands where it did."""
    surf = lego_parts.surface(lego_parts.BY_PART["3818"].kind, "Paint")
    merged = surf.merged()
    assert len(merged.cells) < len(surf.cells) / 2
    tris = [np.array(t) for t in surf.extra["parents"]]
    for c in merged.cells:
        t = tris[c.parent]
        n = np.cross(t[1] - t[0], t[2] - t[0])
        n /= np.linalg.norm(n)
        assert np.abs((c.map(c.poly) - t[0]) @ n).max() < 1e-3  # on its LDraw triangle
    owner = {}
    for i, c in enumerate(merged.cells):
        for q, _ in c.pieces or [(c.poly, None)]:
            owner[tuple(np.round(Polygon(q).representative_point().coords[0], 6))] = i
    for c in surf.cells:
        i = owner[tuple(np.round(Polygon(c.poly).representative_point().coords[0], 6))]
        assert merged.cells[i].parent == c.parent
        assert np.abs(merged.cells[i].map(c.poly) - c.map(c.poly)).max() < 1e-3


def test_collapse_plain_writes_untouched_triangles_whole():
    spec = lego_parts.BY_PART["3818"]
    surf = lego_parts.surface(spec.kind, "Paint")
    printed = set(sorted({c.parent for c in surf.cells})[::5][:2])
    faces = [(4 if c.parent in printed else 16, np.array(c.poly), i) for i, c in enumerate(surf.cells)]
    keep, lines, _ = lego_parts.collapse_plain(faces, surf)
    # a printed triangle all one colour is written once as well, in that colour, unless plain
    # gap pieces lie on it
    fill = surf.extra["parent_fill"]
    cut = {i for i in printed if fill.get(str(i))}
    assert {surf.cells[f[2]].parent for f in keep} == cut
    assert len(lines) == len(surf.extra["parents"]) - len(cut) + sum(len(fill[str(i)]) for i in cut)
    assert sum(ln.startswith("3 4 ") for ln in lines) == len(printed - cut)


def test_collapse_plain_keeps_a_triangle_of_two_colours_as_its_faces():
    spec = lego_parts.BY_PART["3818"]
    surf = lego_parts.surface(spec.kind, "Paint")
    by = {}
    for i, c in enumerate(surf.cells):
        by.setdefault(c.parent, []).append(i)
    p = next(k for k, v in by.items() if len(v) > 1)
    faces = [(4 if c.parent == p else 16, np.array(c.poly), i) for i, c in enumerate(surf.cells)]
    k = next(n for n, f in enumerate(faces) if f[2] == by[p][0])
    faces[k] = (1, *faces[k][1:])
    keep, lines, _ = lego_parts.collapse_plain(faces, surf)
    assert {surf.cells[f[2]].parent for f in keep} == {p} and len(keep) == len(by[p])
    assert not any(ln.startswith(("3 4 ", "3 1 ")) for ln in lines)


def test_collapse_plain_writes_an_unprinted_subfile_as_its_reference():
    # 86500: the print takes s\86500s02.dat's outer rim band too, but where none of it is printed the
    # subfile is the reference again, and its own lines come out of the base.
    spec = lego_parts.BY_PART["3818"]
    surf = lego_parts.surface(spec.kind, "Paint")
    parents = sorted({c.parent for c in surf.cells})
    printed = {parents[0]}
    ref, own = ["1 16 0 0 0 1 0 0 0 1 0 0 0 1 s/x.dat"], ["2 24 0 0 0 1 0 0"]
    tri = [np.round(np.array(t, float), 4) for t in surf.extra["parents"]]
    edges = lambda t: {frozenset((tuple(t[a]), tuple(t[(a + 1) % 3]))) for a in range(3)}  # noqa: E731
    # three triangles in a row, none on an edge of the printed one (that one would stay inlined: #65)
    s0 = next(i for i in range(1, len(tri) - 2) if not any(edges(tri[k]) & edges(tri[0]) for k in range(i, i + 3)))
    surf.extra["subs"] = [{"ref": ref, "tris": [s0, s0 + 3], "lines": own},  # none printed: back to the reference
                          {"ref": ["1 16 0 0 0 1 0 0 0 1 0 0 0 1 s/y.dat"], "tris": [0, 2], "lines": ["5 24 0"]}]
    faces = [(4 if c.parent in printed else 16, np.array(c.poly[:3]), i) for i, c in enumerate(surf.cells)]
    keep, lines, drop = lego_parts.collapse_plain(faces, surf)
    assert ref[0] in lines and "s/y.dat" not in " ".join(lines) and drop == own
    assert len(lines) == 1 + len(surf.extra["parents"]) - 3 - 1 + len(surf.extra["parent_fill"].get(str(parents[0]), []))
    assert lego_parts.without(["a", "2 24 0 0 0 1 0 0", "b", "2 24 0 0 0 1 0 0"], own) == ["a", "b", "2 24 0 0 0 1 0 0"]


def test_autoparts_face_objects_and_original_build():
    from tex2ldraw import autoparts
    from tex2ldraw.geomdump import FaceMesh
    names = ["VME_11076371_2DP_Front_1", "Shell"]
    faces = autoparts.face_objects("11076371", {"Front": "1_0_VME_11076371_2DP_Front_1.png",
                                                "Paint": "1_0_VME_11076371_3DP_Paint_1.png"}, names)
    assert dict(faces) == {"Front": "VME_11076371_2DP_Front_1", "Paint": "Shell"}  # no Paint object: the shell's UVs
    # a multi-colour mould (112233, a fish head): the print spans every colour-change object's UVs
    names = ["Exp_ColorChange_3", "Shell", "Exp_ColorChange_10", "Exp_ColorChange_1", "Exp_ColorChange_2", "Studs"]
    faces = autoparts.face_objects("11218877", {"Paint": "1082811_0_VME_11218877_3DP_Paint_1.png"}, names)
    assert dict(faces) == {"Paint": "Shell+Exp_ColorChange_1+Exp_ColorChange_2+Exp_ColorChange_3+Exp_ColorChange_10"}
    quad = np.array([[[0, 0, 0], [10, 0, 0], [10, 10, 0]], [[0, 0, 0], [10, 10, 0], [0, 10, 0]]], float)
    uvs = np.array([[[0, 1], [1, 1], [1, 0]], [[0, 1], [1, 0], [0, 0]]], float)
    objs = {"VME_x_2DP_Front_1": FaceMesh(quad, uvs), "Shell": FaceMesh(quad + [0, 0, 1], uvs)}
    spec = lego_parts.PartSpec("d", "autod", "d", "t", (("Front", "VME_x_2DP_Front_1"),))
    e = autoparts.fit_original(spec, objs)
    assert e["original"] and len(e["common"]) == 2  # the shell stays, the print layer floats on it
    (cell,) = e["faces"]["Front"]["cells"]  # one flat facet, one affine map
    assert e["faces"]["Front"]["plain"] == [] and len(cell["poly"]) == 4


def test_a_print_on_the_second_uv_set(tmp_path, monkeypatch):
    """Builder app OBJs keep a mesh's second UV set as "#vt1" lines; a whole-part print goes on
    whichever set puts it on the mesh (69962, a dog: its eyes and nose only land with UV1)."""
    from PIL import Image
    from tex2ldraw import autoparts, geomdump
    obj = tmp_path / "x.obj"
    # one quad: UV0 puts it in the left half of the texture, UV1 in the right half
    obj.write_text("# x;A from the LEGO Builder app (here), metres, Y up, with UV1\no Shell\n"
                   "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                   "vt 0 0\nvt 0.5 0\nvt 0.5 1\nvt 0 1\n"
                   "#vt1 0.5 0\n#vt1 1 0\n#vt1 1 1\n#vt1 0.5 1\n"
                   "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
                   "o Studs\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 0 0\nvt 0 0\nf 5/5 6/6 7/7\n", encoding="utf-8")
    objs = geomdump.load_obj(str(obj))
    assert objs["Studs"].uvs1 is None and objs["Shell"].uvs1[0, 1].tolist() == [1, 0]
    assert geomdump.joined(objs, "Shell@uv1").uvs.max(axis=(0, 1))[0] == 1
    assert geomdump.joined(objs, "Shell").uvs.max(axis=(0, 1))[0] == 0.5
    img = np.zeros((64, 64, 4), np.uint8)
    img[20:40, 40:60, 3] = 255  # the print sits in the right half: on UV1
    Image.fromarray(img).save(tmp_path / "1_0_VME_1_3DP_Paint_1.png")
    monkeypatch.setattr(autoparts, "_texture_path", lambda n: str(tmp_path / n))
    faces = {"Paint": "1_0_VME_1_3DP_Paint_1.png"}
    assert autoparts.second_uv_set((("Paint", "Shell"),), faces, objs) == (("Paint", "Shell@uv1"),)
    img[:] = 0
    img[20:40, 4:24, 3] = 255  # ... in the left half: UV0 stays
    Image.fromarray(img).save(tmp_path / "1_0_VME_1_3DP_Paint_1.png")
    assert autoparts.second_uv_set((("Paint", "Shell"),), faces, objs) == (("Paint", "Shell"),)


def test_each_object_takes_the_uv_set_its_print_runs_across(tmp_path, monkeypatch):
    """Two UV sets that cover the print alike (105708, a head painted all round), and objects that
    need one each (112519: the face on UV1, hair and hat on UV0): the set whose seams don't cut
    the print, object by object (releases issues #59 and #60)."""
    from PIL import Image
    from tex2ldraw import autoparts, geomdump

    def two_quads(name, z, du, right_first):
        # two quads side by side; one set lays them side by side in the texture too, the other
        # turns the second one upside down, so a bar across both is cut at their shared edge
        right = [(0, 0), (.25, 0), (.25, .5), (0, .5), (.25, 0), (.5, 0), (.5, .5), (.25, .5)]
        wrong = right[:4] + [(.25, .5), (.5, .5), (.5, 0), (.25, 0)]
        first, second = (right, wrong) if right_first else (wrong, right)
        return (f"o {name}\n" + "".join(f"v {x} {y} {z}\n" for x, y in [(0, 0), (1, 0), (1, 1), (0, 1), (2, 0), (2, 1)])
                + "".join(f"vt {u + du} {v}\n" for u, v in first) + "".join(f"#vt1 {u + du} {v}\n" for u, v in second))
    obj = tmp_path / "x.obj"
    obj.write_text("# x;A from the LEGO Builder app (here), metres, Y up, with UV1\n"
                   + two_quads("Shell", 0, 0, False) + "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\nf 2/5 5/6 6/7\nf 2/5 6/7 3/8\n"
                   + two_quads("Exp_ColorChange_1", 1, .5, True)
                   + "f 7/9 8/10 9/11\nf 7/9 9/11 10/12\nf 8/13 11/14 12/15\nf 8/13 12/15 9/16\n", encoding="utf-8")
    objs = geomdump.load_obj(str(obj))
    img = np.zeros((64, 64, 4), np.uint8)
    img[54:61, 6:26] = img[54:61, 38:58] = 255  # a bar across each object's two quads
    name = "1_0_VME_1_3DP_Paint_1.png"
    Image.fromarray(img).save(tmp_path / name)
    monkeypatch.setattr(autoparts, "_texture_path", lambda n: str(tmp_path / n))
    both = "Shell+Exp_ColorChange_1"
    cover = [autoparts.print_coverage(str(tmp_path / name), geomdump.joined(objs, k).uvs)
             for k in (both, "Shell@uv1+Exp_ColorChange_1@uv1")]
    assert cover == [1.0, 1.0]  # the cover alone cannot tell
    shell = objs["Shell"]
    broken, printed = autoparts.seam_breaks(str(tmp_path / name), shell.tris, shell.uvs)
    assert broken > autoparts.SEAM_LEAST and broken == pytest.approx(printed)
    assert autoparts.seam_breaks(str(tmp_path / name), shell.tris, shell.uvs1) == (0.0, 0.0)
    assert autoparts.second_uv_set((("Paint", both),), {"Paint": name}, objs) == (("Paint", "Shell@uv1+Exp_ColorChange_1"),)


@pytest.mark.parametrize("part,m", [("3817c", "1 0 0 0 1 0 0 0 1"), ("3816c", "-1 0 0 0 1 0 0 0 1")])
def test_legs_use_the_library_subfiles(part, m):
    # releases #37: the leg's rest is s\3817cs02.dat ("without Front and Side Surfaces"), and with a
    # plain side s\3817cs01.dat ("without Front Surfaces"), as LDraw's 3817c.dat writes it
    from tex2ldraw import partcut
    cs01, cs02 = (f"1 16 0 0 0 {m} s\\3817cs0{n}.dat" for n in (1, 2))
    both, front = lego_parts.base_lines(part, {"front", "side"}), lego_parts.base_lines(part, {"front"})
    assert cs02 in both and cs01 not in both
    assert cs01 in front and cs02 not in front
    assert cs01 in lego_parts.base_lines(part, set()) and cs02 in lego_parts.base_lines(part, {"side"})
    assert not any(l.endswith(".dat") and "3817c" not in l for l in both)  # no primitives copied in
    assert partcut.WITHOUT_SURFACES.search("~Minifig Leg Left without Front and Side Surfaces")


def test_hips_keep_the_library_subfile_without_the_decorated_surface():
    # releases #33: the hips' undecorated rest is s\3815bs01.dat, as LDraw's own printed hips have it
    from tex2ldraw import lego_parts, partcut
    assert partcut.UNPATTERNABLE.search("~Minifig Hips without Decorated Surface")
    lines = lego_parts.base_lines("3815b", {"front"})
    assert lines[0] == r"1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\3815bs01.dat"
    assert not any(l.endswith(("hipstud.dat", "box2-5.dat")) for l in lines)


def test_a_flat_print_keeps_its_triangle_whole():
    # releases #39: a triangle the texture lies on as one flat image is one cell, not 3 LDU cells
    # whose corners on its edges were T-junctions beside plain subparts; a bent mapping still splits
    t = np.array([[0.0, 0, 0], [9, 0, 0], [0, 9, 0]])
    parts = lego_parts._split(t, 3.0)
    flat = [np.c_[s[:, 0] * 4 + 10, s[:, 1] * 4 + 20] for s in parts]
    assert np.allclose(lego_parts._whole(t, parts, flat), [[10, 20], [46, 20], [10, 56]])
    bent = [np.c_[s[:, 0] * 4 + 10 + (s[:, 0] * s[:, 1]) * 0.2, s[:, 1] * 4 + 20] for s in parts]
    assert lego_parts._whole(t, parts, bent) is None


def test_a_piece_torn_across_a_seam_in_one_island_takes_its_centres_map():
    # Releases issue #48: a shoe's texture strip wraps round the heel and meets itself, so a piece's
    # corners there can map to both ends of the strip: turned over, or stretched far past its centre's map
    from tex2ldraw.lego_parts import _torn
    s = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    one = s[:, :2] * 0.01
    assert not _torn(s, one, one)
    assert not _torn(s, one * 1.5, one)  # a little more stretched: still the same map
    assert _torn(s, one[[0, 2, 1]], one)  # turned over
    torn = one.copy(); torn[1] = [0.5, 0]  # one corner at the strip's other end
    assert _torn(s, torn, one)


def test_a_minidoll_torsos_neck_peg_takes_no_print():
    peg = np.array([[0.0, -19.3, 4.2], [3.0, -19.3, 0.2], [0.0, -10.0, -3.8]])   # within 4 LDU of its axis
    shoulder = np.array([[0.0, -8.0, 4.0], [9.0, -8.0, 0.2], [0.0, -8.0, -3.8]])  # reaches out over the body
    assert lego_parts.protected("1006030", peg)
    assert not lego_parts.protected("1006030", shoulder)
    assert not lego_parts.protected("3001", peg)


def test_a_fits_share_of_faces_off_the_part_tells_a_wall_on_the_wrong_side():
    from tex2ldraw import geomdump

    def box_wall(z):  # a wall 80 x 72 at z, as two triangles
        a, b, c, d = [-40, 0, z], [40, 0, z], [40, 72, z], [-40, 72, z]
        return np.array([[a, b, c], [a, c, d]], float)
    target = geomdump.FaceMesh(box_wall(10.0), np.zeros((2, 3, 2)))
    mine = box_wall(-10.0)
    assert geomdump._off_share(mine, target, np.eye(3), np.zeros(3)) == 1.0
    assert geomdump._off_share(mine, target, geomdump.quarter_turns((0, 2, 0)), np.zeros(3)) == 0.0


def test_collapse_plain_keeps_a_subfile_beside_cut_cells_inlined():
    # releases #65: a printed triangle written in its cells is cut along its edges; a subfile sharing
    # one of those edges stays inlined (its triangles are cut to match), not its reference, whose edge
    # would have a T-junction at each cut.
    spec = lego_parts.BY_PART["3818"]
    surf = lego_parts.surface(spec.kind, "Paint")
    parents = [np.round(np.array(t, float), 4) for t in surf.extra["parents"]]
    by = {}
    for i, c in enumerate(surf.cells):
        by.setdefault(c.parent, []).append(i)
    edges = lambda t: {frozenset((tuple(t[a]), tuple(t[(a + 1) % 3]))) for a in range(3)}  # noqa: E731
    p = next(k for k, v in sorted(by.items()) if len(v) > 1)
    j = next(i for i in range(len(parents)) if i != p and edges(parents[i]) & edges(parents[p]))
    far = next(i for i in range(len(parents)) if i not in (p, j) and not edges(parents[i]) & edges(parents[p]))
    faces = [(4 if c.parent == p else 16, np.array(c.poly), i) for i, c in enumerate(surf.cells)]
    k = next(n for n, f in enumerate(faces) if f[2] == by[p][0])
    faces[k] = (1, *faces[k][1:])  # two colours: written in its cells
    beside, away = ["1 16 0 0 0 1 0 0 0 1 0 0 0 1 s/beside.dat"], ["1 16 0 0 0 1 0 0 0 1 0 0 0 1 s/away.dat"]
    surf.extra["subs"] = [{"ref": beside, "tris": [j, j + 1], "lines": ["2 24 1"]},
                          {"ref": away, "tris": [far, far + 1], "lines": ["2 24 2"]}]
    _, lines, drop = lego_parts.collapse_plain(faces, surf)
    assert beside[0] not in lines and away[0] in lines and drop == ["2 24 2"]


def test_a_print_lying_on_another_keeps_its_triangles():
    """Two print objects on the same place (24593's front and the Shell under it, issue #85): the one
    made for its print takes every triangle there, and the other still has them all printed alone."""
    if not find_file("3005.dat"):
        pytest.skip("needs the LDraw library")
    from tex2ldraw.geomdump import FaceMesh
    whole = flatten_part("3005.dat").tris
    n = lego_parts._normals(whole)
    side = whole[(n[:, 2] < -0.9) & (np.abs(whole[..., 2] + 10).max(1) < 1e-6)]
    assert len(side)
    uvs = np.stack([(side[..., 0] + 10) / 20, 1 - side[..., 1] / 24], -1)
    # alternately nearer and further than the other: nearest alone gave every other triangle away
    off = np.where(np.arange(len(side)) % 2, 0.04, -0.04)[:, None, None] * [0, 0, 1.0]
    meshes = {"VME_1_Front": FaceMesh(side + [0, 0, 0.02], uvs), "Shell": FaceMesh(side + off * 0.5, uvs)}
    spec = lego_parts.PartSpec("1", "t1", "3005", "t", (("Paint", "Shell"), ("Front", "VME_1_Front")))
    e = lego_parts._fit_aligned(spec, meshes, 0.0, 1.2)
    assert e["faces"]["Front"]["triangles"] == len(side) and e["faces"]["Paint"]["triangles"] == 0
    assert e["alone"]["Paint"]["faces"]["Paint"]["triangles"] == len(side)
    assert e["faces"]["Paint"]["coverage"] > 0.9 and "Front" not in e["alone"]
    data = {"3005": e}
    count = lambda faces: len([l for l in lego_parts.base_lines("3005", faces, data) if l[:2] in ("3 ", "4 ")])
    assert count({"paint"}) == count({"front"}) == count({"front", "paint"}) < count(set())
