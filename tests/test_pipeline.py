import os

import numpy as np
import pytest
from PIL import Image, ImageDraw

from tex2ldraw.colors import load_ldconfig
from tex2ldraw.ldraw_out import FacePlacement, write_dat
from tex2ldraw.pipeline import Options, convert
from tex2ldraw.regions import cut_edge_contacts, fix_diagonals, label_regions
from tex2ldraw.score import mesh_check

COLORS = load_ldconfig()


def _rgba(code):
    return COLORS[code].rgb + (255,)


def _draw(path, size=(240, 120), aa=4, transparent=False):
    W, H = size[0] * aa, size[1] * aa
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0) if transparent else _rgba(15))
    d = ImageDraw.Draw(im)
    d.ellipse([20 * aa, 10 * aa, 110 * aa, 100 * aa], fill=_rgba(4))             # red disc
    d.ellipse([45 * aa, 35 * aa, 85 * aa, 75 * aa], fill=_rgba(15))            # hole in it
    d.rectangle([130 * aa, 20 * aa, 220 * aa, 60 * aa], fill=_rgba(1))           # blue box
    d.line([130 * aa, 90 * aa, 230 * aa, 70 * aa], fill=_rgba(0), width=3 * aa)  # thin black line
    d.rectangle([150 * aa, 30 * aa, 160 * aa, 40 * aa], fill=_rgba(14))         # island in island
    im.resize(size, Image.LANCZOS).save(path)


@pytest.fixture(params=[(False, "fewest"), (True, "fewest"), (False, "beautify")], ids=["opaque", "transparent", "beautify"])
def result(tmp_path, request):
    p = str(tmp_path / "t.png")
    transparent, tri = request.param
    _draw(p, transparent=transparent)
    return convert(p, Options(triangulation=tri))


def _min_angle(pts):
    d = np.roll(pts, -1, 0) - pts
    e = -np.roll(d, 1, 0)
    cos = np.einsum("ij,ij->i", d, e) / np.linalg.norm(d, axis=1) / np.linalg.norm(e, axis=1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))).min()


def test_beautify_makes_a_disc_a_fan_from_one_centre_point(tmp_path):
    """A disc's outline points are near a circle, so on its own points it can only be fans
    of long thin triangles from rim points; "beautify" leaves one point in the middle."""
    p = str(tmp_path / "d.png")
    im = Image.new("RGBA", (800, 800), _rgba(15))
    ImageDraw.Draw(im).ellipse([40, 40, 760, 760], fill=_rgba(4))
    im.resize((200, 200), Image.LANCZOS).save(p)
    thin, count, inner = {}, {}, {}
    for tri in ("fewest", "beautify"):
        res = convert(p, Options(triangulation=tri, quads=False))
        disc = [np.asarray(f[1]) for f in res.faces if f[0] == 4]
        thin[tri] = sum(_min_angle(t) < 5 for t in disc)
        count[tri] = len(disc)
        rim = {tuple(q) for c in res.vectors["chains"] for q in c["pts"]}
        inner[tri] = {tuple(q) for t in disc for q in t} - rim
        m = mesh_check(res.faces, res.work_w, res.work_h)
        assert m["open_edges"] == 0 and m["overused_edges"] == 0
    # what is left is fan triangles between rim points that tracing put close together
    assert thin["fewest"] > 10 and thin["beautify"] <= thin["fewest"] / 4, thin
    assert not inner["fewest"] and len(inner["beautify"]) == 1  # one centre point ...
    cx, cy = next(iter(inner["beautify"]))
    assert abs(cx - res.work_w / 2) < 0.02 * res.work_w and abs(cy - res.work_h / 2) < 0.02 * res.work_h
    assert count["beautify"] <= count["fewest"] + 2  # ... and no more faces than it needs


def test_mesh_is_watertight(result):
    m = mesh_check(result.faces, result.work_w, result.work_h)
    assert m["open_edges"] == 0
    assert m["overused_edges"] == 0
    assert m["area_ratio"] == pytest.approx(1.0, abs=1e-9)


def test_colours_are_ldraw_codes(result):
    assert set(result.codes_used) <= set(COLORS) | {16}
    assert {4, 1, 0, 14, 15} <= set(result.codes_used)  # every drawn colour survives snapping


def test_faces_wound_consistently_and_convex(result):
    for _, pts in result.faces:
        assert len(pts) in (3, 4)
        d = np.roll(pts, -1, 0) - pts
        cr = d[:, 0] * np.roll(d, -1, 0)[:, 1] - d[:, 1] * np.roll(d, -1, 0)[:, 0]
        assert np.all(cr > 0), "face must be convex with positive (CW-on-screen) winding"


def test_narrow_edge_contacts_are_cut_off():
    c = np.zeros((30, 40), int)
    c[5:20, 10:30] = 1   # a letter...
    c[20:30, 16:22] = 1  # ... whose soft end, 6 px wide, runs off the bottom edge
    c[0:30, 34:40] = 2   # a stripe along the right edge: a long stretch there, so it keeps its ends
    out = cut_edge_contacts(c, 10)
    assert (out[20:30, 16:22] == 0).all() and (out[5:20, 10:30] == 1).all()
    assert (out == 2).sum() == (c == 2).sum()
    assert (cut_edge_contacts(c, 5) == c).all()  # 6 px is wide enough there
    assert (cut_edge_contacts(c, 0) == c).all()


def test_fix_diagonals_removes_pinches():
    c = np.array([[1, 2], [2, 1]])
    f = fix_diagonals(c)
    a, b, d, e = f[0, 0], f[0, 1], f[1, 0], f[1, 1]
    assert not ((a == e) and (b != a) and (d != a))
    assert not ((b == d) and (a != b) and (e != b))
    assert label_regions(f).max() + 1 <= 3


def test_dat_output(tmp_path, result):
    out = tmp_path / "x.dat"
    n = write_dat(str(out), result.faces, FacePlacement.tile_top(2, 1), result.work_w, result.work_h,
                  title="t", name="x.dat", base_subfile=r"s\3069bs01.dat")
    lines = out.read_text().splitlines()
    assert "0 BFC CERTIFY CCW" in lines
    geo = [l.split() for l in lines if l[:2] in ("3 ", "4 ")]
    assert len(geo) == n
    for g in geo:
        v = np.array(g[2:], float).reshape(-1, 3)
        assert np.all(v[:, 1] == 0)                       # on the tile top
        assert np.all(np.abs(v[:, 0]) <= 20) and np.all(np.abs(v[:, 2]) <= 10)


def test_place_pattern_moves_and_scales_the_artwork():
    from tex2ldraw.pipeline import place_pattern
    rgb = np.zeros((100, 200, 3), np.uint8)
    alpha = np.zeros((100, 200), np.uint8)
    alpha[40:60, 90:110] = 255  # a square in the middle
    _, a = place_pattern(rgb, alpha, 10, -20, 100)  # 10% right = 20 px, 20% up = 20 px
    ys, xs = np.nonzero(a > 128)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (110, 129, 20, 39)
    _, a = place_pattern(rgb, alpha, 0, 0, 50)  # half size about the centre
    ys, xs = np.nonzero(a > 128)
    assert 94 <= xs.min() <= 96 and 104 <= xs.max() <= 106 and 44 <= ys.min() <= 46 and 54 <= ys.max() <= 56
    _, a = place_pattern(rgb, alpha, 0, 0, 100, 50)  # full width, half height
    ys, xs = np.nonzero(a > 128)
    assert (xs.min(), xs.max()) == (90, 109) and 44 <= ys.min() <= 46 and 54 <= ys.max() <= 56
    r, a = place_pattern(rgb, alpha, 0, 0, 100)
    assert r is rgb and a is alpha  # untouched when nothing moves


def test_flatten_bfc_and_conditional_lines():
    from tex2ldraw.ldraw_lib import flatten_text
    text = "\n".join(["0 BFC CERTIFY CW",
                      "3 16 0 0 0 1 0 0 0 1 0",
                      "0 BFC CCW",
                      "4 4 0 0 0 1 0 0 1 1 0 0 1 0",
                      "2 24 0 0 0 1 0 0",
                      "5 24 0 0 0 1 0 0 0 1 0 0 -1 0"])
    f = flatten_text(text)
    assert f.tri_winding.tolist() == [-1, 1, 1]  # CW triangle, then the CCW quad's two halves
    s = f.tri_source.tolist()
    assert s[1] == s[2] != s[0]  # the quad's halves share a source
    assert f.cond.shape == (1, 4, 3) and f.lines.shape == (1, 2, 3)
    assert flatten_text("3 16 0 0 0 1 0 0 0 1 0").tri_winding.tolist() == [0]  # not certified


def test_part_tree_nodes(tmp_path):
    from tex2ldraw.ldraw_lib import flatten_text, part_tree
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "half.dat").write_text("0 ~Half\n0 BFC CERTIFY CCW\n3 16 0 0 0 1 0 0 0 1 0\n")
    text = "\n".join(["0 BFC CERTIFY CCW",
                      "1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\half.dat",
                      "1 16 0 0 0 -1 0 0 0 1 0 0 0 1 s\\half.dat",
                      "0 // Front pattern",
                      "3 4 0 0 0 1 0 0 0 1 0",
                      "2 24 0 0 0 1 0 0"])
    nodes, index = part_tree(text, extra_dirs=(str(tmp_path),))
    assert [(n["section"], n["label"]) for n in nodes] == [
        ("Symmetric half", "s\\half.dat"), ("Symmetric half", "s\\half.dat (mirrored)"),
        ("Front pattern", "Faces"), ("Front pattern", "Edges")]
    assert nodes[0]["title"] == "~Half"
    f = flatten_text(text, extra_dirs=(str(tmp_path),))
    assert [index[s] for s in f.tri_source] == [0, 1, 2]
    assert [index[s] for s in f.line_source] == [3]


def test_conditional_lines_only_on_shallow_bends():
    import math
    from tex2ldraw.ldraw_out import conditional_lines, part_text

    def quad(a, b, c, d):
        return "4 4 " + " ".join(f"{v:g}" for p in (a, b, c, d) for v in p)

    flat = [quad((0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)), quad((10, 0, 0), (20, 0, 0), (20, 10, 0), (10, 10, 0))]
    assert conditional_lines(flat) == []
    t = math.radians(22.5)  # a 16-segment cylinder's facet angle
    x, z = round(10 + 10 * math.cos(t), 3), round(10 * math.sin(t), 3)
    bent = [flat[0], quad((10, 0, 0), (x, 0, z), (x, 10, z), (10, 10, 0))]
    (line,) = conditional_lines(bent)
    v = line.split()
    assert v[:2] == ["5", "24"] and {tuple(v[2:5]), tuple(v[5:8])} == {("10", "0", "0"), ("10", "10", "0")}
    corner = [flat[0], quad((10, 0, 0), (10, 0, 10), (10, 10, 10), (10, 10, 0))]  # 90 degrees: a real edge
    assert conditional_lines(corner) == []
    text, n = part_text([("p", bent)], title="t", name="t.dat", cond_lines=True)
    assert n == 2 and text.count("\n5 24 ") == 1
    assert "\n5 " not in part_text([("p", bent)], title="t", name="t.dat", cond_lines=False)[0]


def _greys(path, size=200, aa=4):
    """White and black with grey tassels: every grey lies on the white-black line."""
    W = size * aa
    im = Image.new("RGB", (W, W), (240, 240, 240))
    d = ImageDraw.Draw(im)
    for x in range(10, size, 40):
        d.rectangle([x * aa, 0, (x + 6) * aa, W], fill=(50, 50, 50))           # dark stripes
    d.rectangle([60 * aa, 60 * aa, 80 * aa, 120 * aa], fill=(140, 140, 140))  # solid mid grey
    d.rectangle([120 * aa, 90 * aa, 135 * aa, 150 * aa], fill=(140, 140, 140))
    im.resize((size, size), Image.LANCZOS).save(path)


def test_solid_grey_is_not_taken_for_anti_aliasing(tmp_path):
    from tex2ldraw.pipeline import quantize_image
    p = str(tmp_path / "g.png")
    _greys(p)
    q = quantize_image(p, Options(colors=3), COLORS)
    greys = [c for c, rgb in zip(q.cluster_codes, q.cluster_rgb) if 110 < rgb.mean() < 170]
    assert len(greys) == 1 and len(q.cluster_codes) == 3


def test_fixed_palette_without_keep(tmp_path):
    from tex2ldraw.pipeline import quantize_image
    p = str(tmp_path / "g.png")
    _greys(p)
    q = quantize_image(p, Options(palette=[15, 0]), COLORS)
    assert sorted(q.cluster_codes.tolist()) == [0, 15]


@pytest.mark.parametrize("palette", [None, [0, 15, 316]])
def test_lego_ink_snaps_to_its_code(palette):
    """LEGO's textures draw black as #323232, nearer Metallic_Dark_Grey (87, and 316 where the
    palette asks for it) than Black; with the ink, black is matched at either colour."""
    from tex2ldraw.palette import quantize
    from tex2ldraw.colors import candidate_colors
    rgb = np.full((60, 60, 3), 244, np.uint8)
    rgb[10:40, 10:40] = 50
    alpha = np.full((60, 60), 255, np.uint8)
    cands = candidate_colors(COLORS, palette)
    def square(**kw):  # the code the grey square snaps to, at its own size (no resize ringing)
        q = quantize(rgb, alpha, cands, fixed_palette=bool(palette), target_size=60, **kw)
        return int(q.cluster_codes[q.clusters[25, 25]])
    assert square() == (316 if palette else 87)
    assert square(inks={0: (50, 50, 50)}) == 0


def test_lego_silver_and_titanium_get_the_codes_ldraw_prints_use():
    """LEGO's textures use the exact shades of Flat_Silver (315) and Titanium_Metallic (316), which
    no official print has: they become Metallic_Silver and Metallic_Dark_Grey (#71)."""
    from tex2ldraw.colors import candidate_colors, lego_inks
    from tex2ldraw.palette import quantize, snap_color
    cands = candidate_colors(COLORS)
    rgb = np.full((60, 60, 3), 140, np.uint8)
    rgb[10:40, 10:30] = (62, 60, 57)
    rgb[10:40, 40:50] = 105
    q = quantize(rgb, np.full((60, 60), 255, np.uint8), cands, target_size=60, inks=lego_inks())
    code = lambda x: int(q.cluster_codes[q.clusters[25, x]])
    assert [code(5), code(20), code(45)] == [80, 87, 72]
    # the eyedropper names the same ones, and black at LEGO's shade
    assert [snap_color(v, cands, lego_inks()) for v in [(140,) * 3, (62, 60, 57), (50,) * 3]] == [80, 87, 0]
    assert [c.code for c in candidate_colors(COLORS, [315, 316])] == [315, 316]  # asked for by hand


@pytest.mark.parametrize("rgb", [(215, 230, 150), (211, 220, 146), (204, 233, 145)])
def test_lego_yellowish_green_is_not_light_lime(rgb):
    """LEGO's textures draw Yellowish_Green (326) nearer Light_Lime (120), in these shades (#89)."""
    from tex2ldraw.colors import candidate_colors, lego_inks
    from tex2ldraw.palette import snap_color
    assert snap_color(rgb, candidate_colors(COLORS), lego_inks()) == 326
    assert snap_color(rgb, candidate_colors(COLORS, [15, 120]), lego_inks()) == 120  # asked for by hand


def _dot(path, bg, dots, size=120, aa=4):
    """A background colour with small solid dots of each colour in `dots` (not a blend)."""
    im = Image.new("RGB", (size * aa, size * aa), bg)
    d = ImageDraw.Draw(im)
    for i, c in enumerate(dots):
        x = 10 + i * 25
        d.rectangle([x * aa, 10 * aa, (x + 15) * aa, 25 * aa], fill=c)
    im.resize((size, size), Image.LANCZOS).save(path)


def test_colour_count_is_exact(tmp_path):
    """colors=N always gives exactly N distinct codes, for every N the tree offers."""
    from tex2ldraw.pipeline import quantize_image
    p = str(tmp_path / "dots.png")
    _dot(p, COLORS[15].rgb, [COLORS[c].rgb for c in (0, 4, 1, 2, 14, 71)])
    q0 = quantize_image(p, Options(), COLORS)
    assert q0.auto_count == len(set(q0.cluster_codes.tolist()))
    for n in range(1, q0.max_count + 1):
        codes = quantize_image(p, Options(colors=n), COLORS).cluster_codes.tolist()
        assert len(codes) == n and len(set(codes)) == n  # exact, no duplicates


def test_group_ids_are_nested_across_counts(tmp_path):
    """Raising the cut by one never reshuffles an existing group: it only ever
    splits one group into two, so every smaller cut's groups are a refinement
    boundary of the larger cut's (ids already handed out keep their meaning)."""
    from tex2ldraw import palette as P
    from tex2ldraw.colors import srgb_to_lab
    rng = np.random.default_rng(0)
    centers = rng.uniform(0, 100, size=(10, 3))
    counts = rng.uniform(1, 100, size=10)
    merges = P._build_tree(centers, counts)
    split_order = list(reversed(merges))
    prev_id = None
    for n in range(1, 11):
        gid = P._cut(len(centers), split_order, counts, n)
        assert len(set(gid.tolist())) == n
        if prev_id is not None:
            # once two leaves are split apart, a finer cut never remerges them
            for a in range(len(centers)):
                for b in range(len(centers)):
                    if prev_id[a] != prev_id[b]:
                        assert gid[a] != gid[b]
        prev_id = gid


def test_split_gives_a_colour_its_own_slot(tmp_path):
    from tex2ldraw.pipeline import quantize_image
    p = str(tmp_path / "g.png")
    _greys(p)
    base = quantize_image(p, Options(colors=2), COLORS)  # white and black merge the mid greys away
    assert len(base.cluster_codes) == 2
    grey_rgb = (140, 140, 140)  # the solid mid grey block in _greys
    q = quantize_image(p, Options(colors=2, split=[grey_rgb]), COLORS)
    assert len(q.cluster_codes) == 3  # the split adds one, beyond `colors`
    # clicking the same colour again (already its own slot) is a no-op, not another split
    q2 = quantize_image(p, Options(colors=2, split=[grey_rgb, grey_rgb]), COLORS)
    assert len(q2.cluster_codes) == 3


def test_keep_colours(tmp_path):
    from tex2ldraw.pipeline import quantize_image
    p = str(tmp_path / "g.png")
    _greys(p)
    q = quantize_image(p, Options(colors=2, keep=[71]), COLORS)
    assert 71 in q.cluster_codes.tolist() and len(q.cluster_codes) == 3  # the grey gets its own slot, snapped to 71
    q = quantize_image(p, Options(colors=2, keep=[4]), COLORS)    # not in the image at all
    assert 4 in q.cluster_codes.tolist()
    q = quantize_image(p, Options(palette=[15, 0], keep=[71]), COLORS)  # a fixed palette gains it
    assert sorted(q.cluster_codes.tolist()) == [0, 15, 71]


def test_drop_colours(tmp_path):
    from tex2ldraw.pipeline import quantize_image
    p = str(tmp_path / "g.png")
    _greys(p)
    codes = quantize_image(p, Options(colors=3), COLORS).cluster_codes.tolist()
    grey = next(c for c in codes if c not in (0, 15))  # the mid grey it picked on its own
    q = quantize_image(p, Options(colors=3, drop=[grey]), COLORS)
    assert grey not in q.cluster_codes.tolist() and len(q.cluster_codes) == 3  # dropping re-snaps, it does not remove the slot
    q = quantize_image(p, Options(colors=3, keep=[grey], drop=[grey]), COLORS)
    assert grey in q.cluster_codes.tolist()  # keeping a colour beats dropping it
    q = quantize_image(p, Options(palette=[15, 0], drop=[0]), COLORS)
    assert q.cluster_codes.tolist() == [15]


def test_dat_output_is_ccw_facing_up(result):
    """A tile's print, read back with its BFC, is wound CCW as seen from above (-Y)."""
    from tex2ldraw.ldraw_lib import flatten_text
    from tex2ldraw.ldraw_out import ccw_line, flat_part_groups, part_text
    groups, _ = flat_part_groups(result.faces, FacePlacement.tile_top(2, 1), result.work_w, result.work_h)
    text, _ = part_text(groups, title="t", name="x.dat", cond_lines=False)
    flat = flatten_text(text)
    assert np.all(flat.tri_winding == 1)
    n = np.cross(flat.tris[:, 1] - flat.tris[:, 0], flat.tris[:, 2] - flat.tris[:, 0])
    assert np.all(n[:, 1] < 0)
    assert ccw_line("4 16 0 0 0 1 0 0 1 1 0 0 1 0") == "4 16 0 1 0 1 1 0 1 0 0 0 0 0"
    assert ccw_line("1 16 0 0 0 1 0 0 0 1 0 0 0 1 x.dat") == "1 16 0 0 0 1 0 0 0 1 0 0 0 1 x.dat"


@pytest.mark.parametrize("scale", [99.0, 99.4, 99.5, 99.9])
def test_shrunk_print_does_not_bleed_into_padding(tmp_path, scale):
    # A print running to the texture edge is repeated into the padding at 100%; shrunk even a
    # little, the padding is part colour on every side, however thin the gap the placement leaves.
    from tex2ldraw.pipeline import quantize_image, uncovered_sides
    p = str(tmp_path / "solid.png")
    Image.new("RGBA", (256, 256), _rgba(4)).save(p)
    pad = (20, 21, 20, 22)
    assert uncovered_sides(256, 256, 0, 0, scale) == (True, True, True, True)

    def opaque_strips(q):  # the padding in working px, less a pixel for resampling
        m, (l, t, r, b) = q.clusters >= 0, [max(int(n * q.scale) - 1, 0) for n in pad]
        H, W = m.shape
        return m[:, :l], m[:t, :], m[:, W - r:], m[H - b:, :]
    for strip in opaque_strips(quantize_image(p, Options(colors=1, scale=scale), COLORS, pad)):
        assert strip.size and not strip.any()
    assert all(s.all() for s in opaque_strips(quantize_image(p, Options(colors=1), COLORS, pad)))


@pytest.mark.parametrize("scale,fill", [(100, False), (90, False), (110, False), (100, True)])
def test_outlines_are_placed_after_tracing(tmp_path, scale, fill):
    # Traced on the texture as it is, then moved and scaled into the padded frame: the faces cover
    # the whole frame without cracks, part colour where the print doesn't reach, and the vectors
    # stay on the texture whatever the placement.
    from tex2ldraw.pipeline import build_mesh, quantize_image, uncovered_sides
    p = str(tmp_path / "a.png")
    _draw(p)
    pad = (12, 6, 12, 6)
    opt = Options(colors=4, scale=scale, offset_x=2, fill_frame=fill)
    q = quantize_image(p, opt, COLORS, pad, placed=False)
    res = build_mesh(q, opt, COLORS, pad=pad, placed=False)
    st = mesh_check(res.faces, res.work_w, res.work_h)
    assert st["open_edges"] == 0 and st["overused_edges"] == 0
    assert abs(st["area_ratio"] - 1) < 1e-6
    assert res.vectors["space"] == "texture"
    H0, W0 = q.clusters.shape
    pts = np.concatenate([np.asarray(c["pts"]) for c in res.vectors["chains"]])
    assert pts.min() >= 0 and pts[:, 0].max() <= W0 and pts[:, 1].max() <= H0
    # white print; part colour where moved 2% off it, but a print covering the texture (110%) runs
    # on into the padding, like the clamped UVs (pipeline._bleed)
    gap = any(uncovered_sides(*q.source_alpha.shape[::-1], *opt.placement()))
    assert 15 in res.codes_used and (16 in res.codes_used) == gap
    again = build_mesh(q, opt, COLORS, vectors=res.vectors, pad=pad, placed=False)
    assert mesh_check(again.faces, again.work_w, again.work_h)["open_edges"] == 0


@pytest.mark.parametrize("placed", [False, True], ids=["outlines", "pixels"])
@pytest.mark.parametrize("edge", ["neighbour", "repeat", "part"])
def test_edge_fill_of_a_stroke_ending_at_the_edge(tmp_path, edge, placed):
    # Releases issue #13: a white print with a thin black stroke running into its bottom edge, on a
    # surface reaching past that edge, scaled a hair over 100%. "repeat" carries the stroke on to the
    # part's edge (the streak), "neighbour" lets the white take its bit of the padding, "part" leaves
    # the padding part colour.
    from tex2ldraw.pipeline import build_mesh, quantize_image
    im = Image.new("RGBA", (200, 200), _rgba(15))
    ImageDraw.Draw(im).rectangle([97, 100, 103, 199], fill=_rgba(0))
    p = str(tmp_path / "stroke.png")
    im.save(p)
    pad = (0, 0, 0, 24)
    opt = Options(colors=2, scale=100.5, edge_fill=edge)
    q = quantize_image(p, opt, COLORS, pad, placed=placed)
    res = build_mesh(q, opt, COLORS, pad=pad, placed=placed)
    st = mesh_check(res.faces, res.work_w, res.work_h)
    assert st["open_edges"] == 0 and st["overused_edges"] == 0
    from shapely.geometry import Polygon, box
    strip = box(0, res.work_h * (200 + 12) / (200 + 24), res.work_w, res.work_h)  # well inside the padding
    in_pad = {c for c, pts in res.faces if Polygon(pts).buffer(0).intersection(strip).area > 1e-6}
    assert in_pad == {"neighbour": {15}, "repeat": {0, 15}, "part": {16}}[edge], in_pad


def test_faint_rim_and_padding_leave_no_part_colour_frame(tmp_path):
    # A print filling its texture but for a nearly transparent outermost px row (36036's 1086397),
    # on a surface reaching past the texture (padding): it runs to the frame's edge, with no thin
    # frame of part colour round it.
    from tex2ldraw.pipeline import build_mesh, quantize_image
    im = Image.new("RGBA", (120, 120), _rgba(15))
    a = np.array(im)
    a[0, :, 3] = a[-1, :, 3] = a[:, 0, 3] = a[:, -1, 3] = 25
    p = str(tmp_path / "rim.png")
    Image.fromarray(a).save(p)
    pad = (6, 6, 6, 6)
    for placed in (False, True):
        opt = Options(colors=1)
        q = quantize_image(p, opt, COLORS, pad, placed=placed)
        res = build_mesh(q, opt, COLORS, pad=pad, placed=placed)
        assert res.codes_used == [15], placed


def test_an_outline_near_the_edge_is_not_filled_out_to_it():
    """The outline of 87079pr0156 (issue #87) comes to a point, and curves away, within a pixel or two
    of the texture's edge. It is no print running off it, whose rim is as faint all along."""
    from tex2ldraw.pipeline import _solid_edges
    big = Image.new("L", (960, 960))
    d = ImageDraw.Draw(big)
    d.polygon([(480, 4), (900, 300), (900, 700), (60, 700), (60, 300)], fill=255)  # a point at the top
    d.rectangle((300, 600, 660, 959), fill=255)  # and a stretch that runs off the bottom
    alpha = np.array(big.resize((120, 120), Image.BOX))
    alpha[-1] = alpha[-1] // 3  # whose rim is faint
    rgb = np.zeros((120, 120, 3), np.uint8)
    _, got = _solid_edges(rgb, alpha, (1, 1, 1, 1))
    assert (got[0] >= 128).sum() <= 2 and (got[1] >= 128).sum() <= (alpha[1] >= 128).sum() + 1
    assert (got[-1] >= 128).sum() == (alpha[-3] >= 128).sum() > 40
    # a print over the whole texture keeps its corners, though they are faint both ways
    full = np.full((60, 60), 255, np.uint8)
    for side in (full[0], full[-1], full[:, 0], full[:, -1]):
        side[:] = side // 3
    assert (_solid_edges(np.zeros((60, 60, 3), np.uint8), full, (1, 1, 1, 1))[1] == 255).all()


def _edges(lines):
    from collections import Counter
    e = Counter()
    for line in lines:
        t = line.split()
        if t and t[0] in ("3", "4"):
            p = [tuple(t[2 + 3 * k:5 + 3 * k]) for k in range(int(t[0]))]
            for i in range(len(p)):
                e[tuple(sorted((p[i], p[(i + 1) % len(p)])))] += 1
    return e


def test_close_cracks_welds_corners_a_digit_apart_and_splits_t_junctions():
    # Releases issue #17. Two printed cells sharing an edge whose corners came out a last digit
    # apart, and a plain triangle next to a cell cut at its edge's midpoint (a T-junction).
    from tex2ldraw.ldraw_out import close_cracks
    cells = ["3 0 0 100 0 10 100 0 0 100 10", "3 0 10.001 100 0.001 10 100 10 0 100 10"]  # share an edge, at y 100
    plain = ["3 16 0 0 0 0 0 10 -10 0 0"]                                          # edge (0,0,0)-(0,0,10)
    cut = ["3 4 0 0 0 0 0 5 5 0 0", "3 4 0 0 5 0 0 10 5 0 0"]                      # meets it at (0,0,5)
    a, b, c = close_cracks([cells, plain, cut])
    assert len(a) == 2 and a[0] == cells[0] and "10.001" not in a[1]  # welded to the first one's text
    assert len(b) == 2 and all(line.startswith("3 16 ") for line in b)  # the plain one split at (0,0,5)
    e = _edges(a + b + c)
    inner = {k: n for k, n in e.items() if n != 1}
    assert (("0", "0", "0"), ("0", "0", "5")) in inner and (("0", "0", "10"), ("0", "0", "5")) in inner
    assert all(n <= 2 for n in e.values())
    # winding kept: the split triangles face the way the plain one did
    def normal(line):
        p = np.array(line.split()[2:], float).reshape(3, 3)
        return np.cross(p[1] - p[0], p[2] - p[0])
    for line in b:
        assert normal(line) @ normal(plain[0]) > 0
    # lines of other types, and faces with nothing to do, are left as they are
    assert close_cracks([["0 // x", "2 24 0 0 0 1 1 1"]]) == [["0 // x", "2 24 0 0 0 1 1 1"]]


def test_drop_plain_corners_keeps_only_corners_that_matter():
    # Releases issue #39: a corner with one colour all round that adds nothing to the shape goes.
    from tex2ldraw.ldraw_out import drop_plain_corners

    def sheet(lift=0.0, colors=None):
        """A 2 x 2 grid of cells over x 0..20, z 0..10, folded along x 10 (y = x - 10 past it);
        the middle corner (10, 0, 5) is lifted by `lift`. colors: {face number: colour}."""
        def at(x, z):
            return (x, max(0, x - 10) + (lift if (x, z) == (10, 5) else 0), z)
        out = []
        for x in (0, 10):
            for z in (0, 5):
                a, b, c, d = at(x, z), at(x + 10, z), at(x + 10, z + 5), at(x, z + 5)
                for t in ((a, b, c), (a, c, d)):
                    out.append(f"3 {(colors or {}).get(len(out), 16)} " + " ".join(f"{v:g}" for p in t for v in p))
        return out

    def open_edges(lines):
        return {k for k, n in _edges(lines).items() if n == 1}

    def normal(line):
        p = np.array(line.split()[2:], float).reshape(3, 3)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        return n / np.linalg.norm(n)
    flat = sheet()
    (out,) = drop_plain_corners([flat])
    assert not any(" 10 0 5" in line for line in out)  # straight on the fold: gone
    assert len(out) == len(flat) - 2 and open_edges(out) == open_edges(flat)
    assert all(normal(line)[1] < 0 for line in out)  # winding kept (the sheet faces down)
    # a corner the colours change at, or one the shape bends at, stays
    for lines in (sheet(colors={0: 4}), sheet(lift=1.0)):
        assert drop_plain_corners([lines]) == [lines]
    # a corner on an edge line stays too
    assert drop_plain_corners([flat + ["2 24 10 0 5 0 0 5"]]) == [flat + ["2 24 10 0 5 0 0 5"]]


def test_merge_close_corners_puts_a_corner_beside_an_edge_on_it():
    # Releases issues #40 and #41: a print corner 0.1 LDU inside the part's face, beside the corner
    # where the outline crosses the fold (the part's edge), becomes that corner, colours or not.
    from tex2ldraw.ldraw_out import merge_close_corners

    def line(c, *pts):
        return f"3 {c} " + " ".join(f"{v:g}" for p in pts for v in p)
    v = (9.9, 0, 5)
    ring = [(0, 0, 0), (0, 0, 5), (0, 0, 10), (10, 0, 10), (10, 0, 5), (10, 0, 0)]
    left = [line(4 if k % 2 else 16, v, ring[k], ring[(k + 1) % 6]) for k in range(6)]
    right = [line(16, (10, 0, 0), (10, 0, 5), (20, 10, 5)), line(16, (10, 0, 0), (20, 10, 5), (20, 10, 0)),
             line(16, (10, 0, 5), (10, 0, 10), (20, 10, 10)), line(16, (10, 0, 5), (20, 10, 10), (20, 10, 5))]
    facets = [[(0, 0, 0), (10, 0, 0), (10, 0, 10), (0, 0, 10)], [(10, 0, 0), (20, 10, 0), (20, 10, 10), (10, 0, 10)]]
    a, b = merge_close_corners([left, right], facets)
    assert not any("9.9 0 5" in x for x in a) and len(a) == 4 and b == right
    assert {k for k, n in _edges(a + b).items() if n == 1} == {k for k, n in _edges(left + right).items() if n == 1}
    # without the part's faces to go by, a corner 0.1 off another stays; one a hair off does not
    assert merge_close_corners([left, right]) == [left, right]
    hair = [x.replace("9.9 0 5", "9.99 0 5") for x in left]
    assert len(merge_close_corners([hair, right])[0]) == 4
    # issue #42: a shorter reach leaves the corner 0.1 off where it is
    assert merge_close_corners([left, right], facets, reach=0.05, hair=0.02) == [left, right]


def test_snap_onto_edges_moves_a_corner_beside_a_bare_edge_onto_it():
    # No corner of the part's own edge (x = 10) is near the print's corner 0.1 LDU inside it: the corner
    # goes onto that edge, the face left flat along it is dropped, and close_cracks then splits the face
    # across the edge at the new corner, so the two sides still meet.
    from tex2ldraw.ldraw_out import close_cracks, snap_onto_edges

    def line(c, *pts):
        return f"3 {c} " + " ".join(f"{v:g}" for p in pts for v in p)
    v, ring = (9.9, 0, 5), [(0, 0, 0), (10, 0, 0), (10, 0, 10), (0, 0, 10)]
    left = [line(4 if k % 2 else 16, v, ring[k], ring[(k + 1) % 4]) for k in range(4)]
    right = [line(16, (10, 0, 0), (20, 10, 0), (20, 10, 10)), line(16, (10, 0, 0), (20, 10, 10), (10, 0, 10))]
    facets = [[(0, 0, 0), (10, 0, 0), (10, 0, 10), (0, 0, 10)], [(10, 0, 0), (20, 10, 0), (20, 10, 10), (10, 0, 10)]]
    a, b = snap_onto_edges([left, right], facets)
    assert not any("9.9 0 5" in x for x in a) and len(a) == 3 and all("10 0 5" in x for x in a) and b == right
    a, b = close_cracks([a, b])
    assert not {k for k, n in _edges(a + b).items() if n == 1} - {k for k, n in _edges(left + right).items() if n == 1}
    # a corner well away from the edge stays
    far = [x.replace("9.9 0 5", "9 0 5") for x in left]
    assert snap_onto_edges([far, right], facets) == [far, right]


def test_gentle_facet_lines_keep_the_print_nearly_where_it_is():
    # Releases issue #46: where a round part's facets meet at a gentle angle (a head's 22.5°), the line
    # isn't an edge to pull the print onto: a corner 0.1 LDU off it stays, one 0.04 off still goes.
    from tex2ldraw.ldraw_out import merge_close_corners, snap_onto_edges

    def line(c, *pts):
        return f"3 {c} " + " ".join(f"{v:g}" for p in pts for v in p)
    h = 10 * np.tan(np.radians(20))  # the second facet bends up 20°
    facets = [[(0, 0, 0), (10, 0, 0), (10, 0, 10), (0, 0, 10)], [(10, 0, 0), (20, h, 0), (20, h, 10), (10, 0, 10)]]
    right = [line(16, (10, 0, 0), (20, h, 0), (20, h, 10)), line(16, (10, 0, 0), (20, h, 10), (10, 0, 10))]
    ring = [(0, 0, 0), (10, 0, 0), (10, 0, 10), (0, 0, 10)]
    for x, moves in ((9.9, False), (9.96, True)):
        v = (x, 0, 5)
        left = [line(4 if k % 2 else 16, v, ring[k], ring[(k + 1) % 4]) for k in range(4)]
        a, _ = snap_onto_edges([left, right], facets)
        assert (a != left) == moves
    ring6 = [(0, 0, 0), (0, 0, 5), (0, 0, 10), (10, 0, 10), (10, 0, 5), (10, 0, 0)]
    left = [line(4 if k % 2 else 16, (9.9, 0, 5), ring6[k], ring6[(k + 1) % 6]) for k in range(6)]
    assert merge_close_corners([left, right], facets)[0] == left


def test_join_quads_writes_a_flat_convex_pair_as_one_quad():
    from tex2ldraw.ldraw_out import join_quads
    pair = ["3 4 0 0 0 10 0 0 10 0 10", "3 4 0 0 0 10 0 10 0 0 10"]  # a square, cut along 0,0,0 - 10,0,10
    (out,) = join_quads([pair])
    assert len(out) == 1 and out[0].startswith("4 4 ")
    corners = out[0].split()[2:]
    assert sorted(" ".join(corners[k:k + 3]) for k in range(0, 12, 3)) == ["0 0 0", "0 0 10", "10 0 0", "10 0 10"]
    p = np.array(corners, float).reshape(4, 3)  # winding kept: faces the way the triangles did
    t = np.array(pair[0].split()[2:], float).reshape(3, 3)
    assert np.cross(p[2] - p[0], p[3] - p[1]) @ np.cross(t[1] - t[0], t[2] - t[0]) > 0
    # not in one plane, not one colour, a corner lying straight (a triangle, really), or an edge line on the cut
    for lines in (["3 4 0 0 0 10 0 0 10 0 10", "3 4 0 0 0 10 0 10 0 1 10"],
                  ["3 4 0 0 0 10 0 0 10 0 10", "3 1 0 0 0 10 0 10 0 0 10"],
                  ["3 4 0 0 0 10 0 0 10 0 10", "3 4 0 0 0 10 0 10 10 0 20"],  # 10 0 10: straight
                  pair + ["2 24 0 0 0 10 0 10"]):
        assert join_quads([lines]) == [lines]


def test_mesh_check_does_not_count_a_t_junction_as_open():
    from shapely.geometry import box
    faces = [(4, np.array([[0, 0], [10, 0], [10, 10]], float)), (4, np.array([[0, 0], [10, 10], [0, 10]], float)),
             (1, np.array([[10, 0], [20, 0], [10, 5]], float)), (1, np.array([[10, 5], [20, 0], [20, 10]], float)),
             (1, np.array([[10, 5], [20, 10], [10, 10]], float))]  # the right square meets x=10 at (10, 5)
    st = mesh_check(faces, 20, 10, domain=box(0, 0, 20, 10))
    assert st["open_edges"] == 0 and st["overused_edges"] == 0
    gap = faces[:2] + [(1, np.array([[10.5, 0], [20, 0], [20, 10]], float))]  # a real gap still counts
    assert mesh_check(gap, 20, 10, domain=box(0, 0, 20, 10))["open_edges"] > 0


def test_edge_lines_follows_edger2s_angles():
    # Releases issue #43: a cube's 12 edges are 90 degrees (edge lines); a shallow 20 degree fold
    # gets a conditional line; a flat seam nothing; a wedge folded back sharply an edge line.
    from tex2ldraw.ldraw_out import EdgeAngles, edge_lines
    s = 10
    c = [(x, y, z) for x in (0, s) for y in (0, s) for z in (0, s)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    cube = ["4 16 " + " ".join(f"{v:g}" for i in q for v in c[i]) for q in quads]
    (lines,) = edge_lines([cube])
    assert sum(x.startswith("2 ") for x in lines) == 12 and not any(x.startswith("5 ") for x in lines)
    # an edge already drawn gets nothing more
    (more,) = edge_lines([cube + lines])
    assert more == []
    # the edges go with the group of their first face
    a, b = edge_lines([cube[:3], cube[3:]])
    assert len(a) + len(b) == 12 and len(a) > len(b)
    import math
    h = 10 * math.tan(math.radians(20))
    fold = ["3 16 0 0 0 10 0 0 0 0 10", "3 16 10 0 0 10 " + f"{h:g}" + " 10 0 0 10"]
    (f,) = edge_lines([fold])
    assert len(f) == 1 and f[0].startswith("5 24 ")
    flat = ["3 16 0 0 0 10 0 0 0 0 10", "3 16 10 0 0 10 0 10 0 0 10"]
    assert edge_lines([flat]) == [[]]
    # a fold of 150 degrees between normals, wound alike: an edge line (Edger2 without BFC: 30)
    t = math.radians(30)  # the second face folded back to 30 degrees from the first
    wedge = ["3 16 0 0 0 0 0 10 10 0 0", f"3 16 0 0 10 0 0 0 {10 * math.cos(t):g} {10 * math.sin(t):g} 0"]
    (w,) = edge_lines([wedge])
    assert [x[:2] for x in w] == ["2 "]
    # open edges get edge lines only when asked, and the angles are settings
    assert len(edge_lines([fold], EdgeAngles(open=True))[0]) == 5
    assert edge_lines([fold], EdgeAngles(cond=10, edge=30))[0][0].startswith("5 ")
    assert sorted(x[:2] for x in edge_lines([fold], EdgeAngles(cond=10, edge=30))[0]) == ["2 ", "5 "]
    assert EdgeAngles.of({"cond": "45", "edge": None, "open": 1}) == EdgeAngles(cond=45.0, open=True)


def test_mesh_check_counts_open_edges_tjunctions_and_close_corners():
    from tex2ldraw.ldraw_out import mesh_check
    two = ["3 16 0 0 0 10 0 0 0 0 10", "3 16 10 0 0 10 0 10 0 0 10"]
    r = mesh_check(two)
    assert (r["open_edges"], r["tjunctions"], r["close_corners"], r["faces"]) == (4, 0, 0, 2)
    # a corner in the middle of the other triangle's edge, and one 0.02 off a corner
    tj = two + ["3 16 0 0 10 5 0 5 0 0.02 10.01"]
    r = mesh_check(tj)
    assert r["tjunctions"] == 1 and r["close_corners"] == 1


def test_a_small_colour_that_fills_an_area_is_kept_and_scattered_pixels_are_not():
    """A dog's tongue, 84 px of a 512 px torso wrap (0.046% of the print), was dropped as a speck."""
    from tex2ldraw.palette import quantize
    cands = [COLORS[c] for c in (0, 1, 4, 14, 15)]

    def img(red):
        a = np.zeros((512, 512, 3), np.uint8)
        a[:] = COLORS[1].rgb
        a[:, 256:] = COLORS[14].rgb
        a[red] = COLORS[4].rgb
        # shading, as a real print has: the fine colours go to it, not to the resize's ringing
        a = np.clip(a + np.random.default_rng(1).integers(-12, 13, a.shape), 0, 255).astype(np.uint8)
        return a, np.full((512, 512), 255, np.uint8)
    tongue = np.zeros((512, 512), bool)
    tongue[390:396, 294:308] = True  # 84 px in one piece
    q = quantize(*img(tongue), cands)
    with_tongue = q.auto_count
    assert 4 in q.cluster_codes.tolist()
    dust = np.zeros((512, 512), bool)
    dust[np.arange(20, 440, 5), np.arange(30, 450, 5)] = True  # 84 px, none next to another
    q = quantize(*img(dust), cands)
    assert q.auto_count == with_tongue - 1 and 4 not in q.cluster_codes.tolist()
