"""Unrolled layouts (unroll.py): a print LEGO spread over many texture islands, laid out again in
one piece per printed area, on a tube made like a boot (open at the top and the bottom)."""
import numpy as np
import pytest
from PIL import Image

from tex2ldraw import config, unroll
from tex2ldraw.surfaces import Cell, Surface, _affine_from

RINGS, AROUND = 6, 16  # the tube: 6 bands of 16 quads, radius 5, 3 LDU per band
TEX = 512


def tube(islands: bool = True, drop: int | None = None, band: float = 3.0) -> Surface:
    """A tube's triangles as cells. islands: each quad on its own spot of the texture (as LEGO's
    UVs cut a boot up), else the tube unrolled once in one strip. drop: a triangle left out.
    band: each ring's height."""
    cells, k = [], 0
    for r in range(RINGS):
        for a in range(AROUND):
            t0, t1 = 2 * np.pi * a / AROUND, 2 * np.pi * (a + 1) / AROUND
            p = [np.array([5 * np.cos(t), band * y, 5 * np.sin(t)]) for y, t in ((r, t0), (r, t1), (r + 1, t1), (r + 1, t0))]
            if islands:  # quads in a grid, each with a gap round it
                ox, oy = 8 + (a % 12) * 40, 8 + (r * 2 + a // 12) * 40
                q = [np.array(v, float) for v in ((ox, oy), (ox + 30, oy), (ox + 30, oy + 30), (ox, oy + 30))]
            else:
                q = [np.array(v, float) for v in ((a * 30, r * 30), ((a + 1) * 30, r * 30), ((a + 1) * 30, (r + 1) * 30), (a * 30, (r + 1) * 30))]
            for tri in ((0, 1, 2), (0, 2, 3)):
                if drop == k:
                    k += 1
                    continue
                k += 1
                px = np.array([q[i] for i in tri]) * (TEX / 512 if islands else 1.0)
                xyz = np.array([p[i] for i in tri])
                cells.append(Cell(px, _affine_from(px, xyz), flip=False))
    return Surface("tube-test", cells, (TEX, TEX))


@pytest.fixture
def printed(tmp_path, monkeypatch):
    """A texture printed all over (opaque), the unrolled images kept in tmp_path."""
    monkeypatch.setattr(config, "config_path", lambda: str(tmp_path / "settings.json"))
    path = tmp_path / "print.png"
    img = np.zeros((TEX, TEX, 4), np.uint8)
    img[..., 0] = 150
    img[..., 3] = 255
    img[::8, :, 1] = 255  # some lines, so the print has detail
    Image.fromarray(img).save(path)
    return str(path)


def test_a_tube_on_many_islands_unrolls_in_one_piece_cut_once(printed):
    s = tube()
    lay = unroll.layout(printed, s)
    assert lay is not None and len(lay.pieces) == 1 and lay.kept == 0
    assert len(lay.pieces[0]["cuts"]) == 1  # one cut, from the top to the bottom
    cut = np.array(lay.pieces[0]["cuts"][0])
    assert cut[:, 1].min() == pytest.approx(0, abs=1e-6) and cut[:, 1].max() == pytest.approx(3 * RINGS, abs=1e-6)
    # laid flat without folding, and evenly: no triangle squeezed much
    assert lay.pieces[0]["stretch"] > 0.6


def test_the_new_cells_put_every_triangle_where_it_was(printed):
    lay = unroll.layout(printed, tube())
    s = lay.surface
    # each triangle's corners, mapped by the cell that has them, land on its own corners in 3D
    for t, q in zip(lay.tris, lay.new_px):
        c = q.mean(0)
        hit = [cell for cell in s.cells if _inside(cell.poly, c)]
        assert hit, "every triangle lies in a cell"
        got = hit[0].points(q)
        assert np.abs(got - t).max() < 1e-4
    # and the cells cover the atlas's triangles exactly, nothing more
    area = sum(abs(unroll._shoelace(np.asarray(c.poly))) for c in s.cells)
    assert area == pytest.approx(np.abs(unroll._signed(lay.new_px)).sum(), rel=1e-6)


def _inside(poly, p) -> bool:
    from shapely.geometry import Point, Polygon
    return Polygon(poly).buffer(1e-6).contains(Point(p))


def test_the_atlas_carries_the_print(printed):
    lay = unroll.layout(printed, tube())
    atlas = np.asarray(Image.open(lay.image))
    assert atlas.shape[:2] == lay.surface.tex_size[::-1]
    # inside every triangle the print is there (opaque, its red)
    for q in lay.new_px[::7]:
        x, y = q.mean(0).astype(int)
        assert atlas[y, x, 3] == 255 and abs(int(atlas[y, x, 0]) - 150) <= 2


def test_points_move_between_layouts_and_back(printed):
    lay = unroll.layout(printed, tube())
    pts = np.array([q.mean(0) for q in lay.old_px[::5]])
    there = unroll.carry_points(pts, lay.old_px, lay.new_px)
    assert np.abs(unroll.carry_points(there, lay.new_px, lay.old_px) - pts).max() < 1e-6


def test_suggested_for_many_islands_not_for_one(printed):
    hint = unroll.suggest(printed, tube())
    assert hint and hint["areas"] == 1 and hint["islands"] > 3
    assert unroll.suggest(printed, tube(islands=False)) is None


def test_a_small_hole_is_patched_and_needs_no_cut(printed):
    # one triangle missing from a short tube: its rim is small next to the tube's, so it is closed
    lay = unroll.layout(printed, tube(drop=40, band=1.0))
    assert lay is not None and len(lay.pieces) == 1
    assert len(lay.pieces[0]["cuts"]) == 1
    assert len(lay.new_px) == RINGS * AROUND * 2 - 1  # the patch is gone again afterwards


def test_a_big_hole_is_opened_on_the_way_not_with_a_slit_of_its_own(printed):
    # the same triangle missing from a tall tube is a real hole: the cut runs rim, hole, rim
    lay = unroll.layout(printed, tube(drop=40))
    assert lay is not None and len(lay.pieces) == 1
    cuts = [np.array(c) for c in lay.pieces[0]["cuts"]]
    assert len(cuts) == 2
    ends = sorted(y for c in cuts for y in (c[0, 1], c[-1, 1]))
    assert ends[0] == pytest.approx(0, abs=1e-6) and ends[-1] == pytest.approx(3 * RINGS, abs=1e-6)
    assert all(3 - 1e-6 <= y <= 6 + 1e-6 for y in ends[1:3])  # the other two ends on the hole


def test_a_cut_drawn_part_of_the_way_opens_the_piece_there(printed):
    # a short cut on the far side of the tube (angle pi): it goes on to the top and the bottom
    drawn = [[-5.0, 7.0, 0.0], [-5.0, 11.0, 0.0]]
    lay = unroll.layout(printed, tube(), [drawn])
    cuts = lay.pieces[0]["cuts"]
    assert len(cuts) == 1
    c = np.array(cuts[0])
    drawn_part = c[(c[:, 1] > 6.5) & (c[:, 1] < 11.5)]
    assert len(drawn_part) and np.abs(drawn_part[:, 0] + 5).max() < 1e-6  # along the line drawn
    assert np.abs(c[:, 2]).max() < 2.0  # and on to the rims near it (within one quad)
    assert c[:, 1].min() == pytest.approx(0, abs=1e-6) and c[:, 1].max() == pytest.approx(3 * RINGS, abs=1e-6)


def test_nothing_printed_nothing_to_unroll(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: str(tmp_path / "settings.json"))
    path = tmp_path / "clear.png"
    Image.fromarray(np.zeros((TEX, TEX, 4), np.uint8)).save(path)
    assert unroll.layout(str(path), tube()) is None


def test_a_speck_of_paint_on_a_stray_triangle_is_left_out(tmp_path, monkeypatch):
    # the tube printed all over but its last triangle, which has a dot of paint
    monkeypatch.setattr(config, "config_path", lambda: str(tmp_path / "settings.json"))
    s = tube()
    img = np.zeros((TEX, TEX, 4), np.uint8)
    img[..., 0], img[..., 3] = 150, 255
    q = np.asarray(s.cells[-1].poly)  # the last triangle: clear but for a dot
    x0, y0 = q.min(0).astype(int)
    x1, y1 = q.max(0).astype(int)
    img[y0:y1 + 1, x0:x1 + 1, 3] = 0
    cx, cy = q.mean(0).astype(int)
    img[cy - 1:cy + 2, cx - 1:cx + 2, 3] = 255
    path = tmp_path / "speck.png"
    Image.fromarray(img).save(path)
    full = unroll.layout(str(path), s)
    assert full is not None and full.specks == 0  # the dot is on the tube with the rest: one piece
    # the same dot on a triangle off the tube, joined to nothing: a speck
    from tex2ldraw.surfaces import Cell, Surface, _affine_from
    far = np.array([[100.0, 0, 0], [101, 0, 0], [100, 1, 0]])
    stray = Cell(q, _affine_from(q, far), flip=False)
    s2 = Surface("tube-speck", s.cells[:-1] + [stray], (TEX, TEX))
    lay = unroll.layout(str(path), s2)
    assert lay is not None and lay.specks == 1 and len(lay.pieces) == 1
    assert lay.info()["specks"] == 1


def test_move_and_scale_are_in_the_unrolled_print_and_leave_part_colour_round_it(printed):
    # a tile's top: one quad over the whole texture; the print shrunk to 80 % leaves a margin
    q = np.array([[0, 0], [TEX, 0], [TEX, TEX], [0, TEX]], float)
    p = np.array([[0, 0, 0], [40, 0, 0], [40, 0, 10], [0, 0, 10]], float)
    cells = [Cell(q[list(t)], _affine_from(q[list(t)], p[list(t)]), flip=False) for t in ((0, 1, 2), (0, 2, 3))]
    s = Surface("tile-test", cells, (TEX, TEX))
    whole, shrunk = unroll.layout(printed, s), unroll.layout(printed, s, place=(0, 0, 80, 80))
    assert whole.key != shrunk.key
    for lay, edge in ((whole, 255), (shrunk, 0)):
        img = np.asarray(Image.open(lay.image))
        f = lay.new_px.reshape(-1, 2)
        lo, hi = f.min(0), f.max(0)
        at = lambda u, v: img[int(lo[1] + v * (hi - lo)[1]), int(lo[0] + u * (hi - lo)[0]), 3]
        assert at(0.5, 0.5) == 255
        assert at(0.04, 0.5) == edge and at(0.5, 0.95) == edge  # the margin: part colour (transparent)


def test_the_learned_upscale_unrolls_from_the_upscaled_print_at_four_times_the_density(printed, monkeypatch):
    import cv2
    from tex2ldraw import upscale
    seen = []
    def fake(rgb):  # the network stood in for: 4x larger
        seen.append(rgb.shape)
        return cv2.resize(rgb, (rgb.shape[1] * 4, rgb.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    monkeypatch.setattr(upscale, "clean", fake)
    s = tube(islands=False)
    plain, up = unroll.layout(printed, s), unroll.layout(printed, s, upscale="learned")
    assert seen == [(TEX, TEX, 3)] and plain.key != up.key
    w0, w1 = Image.open(plain.image).size[0], Image.open(up.image).size[0]
    assert w1 == unroll.MAX_SIZE or w1 > 3.5 * w0  # four times the px, up to the atlas's largest


def test_a_corner_in_the_middle_of_a_neighbours_edge_becomes_a_corner_of_that_triangle_too():
    # one big triangle, and across its edge (0,0,0)-(4,0,0) two small ones meeting at its middle
    big = np.array([[0, 0, 0], [4, 0, 0], [2, 3, 0]], float)
    small = np.array([[[0, 0, 0], [2, 0, 0], [1, -2, 0]], [[2, 0, 0], [4, 0, 0], [3, -2, 0]]], float)
    tris = np.array([big, *small])
    px = tris[:, :, :2] * 10 + 50
    out_t, out_px, out_c = unroll._conform(tris, px, np.array([0, 1, 2]))
    assert len(out_t) == 4 and sorted(out_c.tolist()) == [0, 0, 1, 2]  # the big one split in two
    halves = out_t[out_c == 0]
    assert all(any(np.allclose(v, [2, 0, 0]) for v in t) for t in halves)
    # the new corner's px is on the big triangle's own edge, and the two halves cover it
    mids = [q[np.argmin(np.linalg.norm(t - [2, 0, 0], axis=1))] for t, q in zip(halves, out_px[out_c == 0])]
    assert all(np.allclose(m, [70, 50]) for m in mids)
    area = lambda t: np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2
    assert sum(area(t) for t in halves) == pytest.approx(area(big))


def test_a_layout_is_sound_only_when_it_holds_the_whole_print_flat():
    def lay(pieces, kept=0, covered=1.0):
        return unroll.Layout("k", "", None, None, None, None, [{"tris": 9, "cuts": [], "stretch": s} for s in pieces],
                             kept, covered=covered)
    assert lay([0.74, 0.75], covered=0.996).sound       # a boot: both sides laid flat
    assert not lay([0.97], kept=1, covered=0.02).sound  # a torso's print all round it: most of it left out
    assert not lay([1.0] * 18, covered=0.69).sound      # a face in shards, a third of it dropped as specks
    assert not lay([0.3], covered=1.0).sound            # squeezed flat


def test_the_page_is_told_whether_the_layout_holds_the_print(printed):
    """An Unrolled layout chosen by itself is left again when it is not sound (releases #51)."""
    lay = unroll.layout(printed, tube())
    assert lay.sound and lay.info()["sound"] is True
    lay.covered = 0.69  # a face in shards
    assert lay.info()["sound"] is False


def test_reach_takes_in_the_part_past_the_print_and_edits_stay_on_the_part(tmp_path, monkeypatch):
    """Releases #50: a band could not be moved up a leg, the piece ended where the print did."""
    monkeypatch.setattr(config, "config_path", lambda: str(tmp_path / "settings.json"))
    path = tmp_path / "boot.png"
    img = np.zeros((TEX, TEX, 4), np.uint8)
    img[:60, :, 0], img[:60, :, 3] = 150, 255  # paint on the lowest two bands only (30 px each)
    img[::8, :, 1] = 255
    Image.fromarray(img).save(path)
    s = tube(islands=False)
    tight, wide = unroll.layout(str(path), s), unroll.layout(str(path), s, reach=7.0)
    # the print's two bands and a ring more; with 7 LDU of room, two bands more (3 LDU each)
    (few,), (more,) = [p["tris"] for p in tight.pieces], [p["tris"] for p in wide.pieces]
    assert 2 * AROUND * 2 < few < 4 * AROUND * 2
    assert few + AROUND * 2 <= more <= 5 * AROUND * 2 and wide.sound
    assert wide.key != tight.key and unroll.layout(str(path), s, reach=0).key == tight.key
    # a point of the tight layout lands on the same spot of the part in the wide one
    mid = tight.new_px[:8].mean(1)
    got = unroll.carry_points(mid, tight.new_px, wide.new_px)
    assert np.abs(got - wide.new_px[:8].mean(1)).max() < 1e-6


def test_reach_keeps_two_printed_areas_apart_and_stops_at_a_sharp_edge():
    # two strips of 4 triangles side by side in one plane, a gap of 2 between them, and a wall
    # standing on the far edge of the second
    def quad(x0, x1, z0=0.0, z1=4.0, up=None):
        p = [(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)] if up is None else \
            [(x0, 0, z0), (x0, -up, z0), (x0, -up, z1), (x0, 0, z1)]
        p = np.array(p, float)
        return [p[[0, 1, 2]], p[[0, 2, 3]]]
    tris = np.array(quad(0, 4) + quad(4, 5) + quad(5, 6) + quad(6, 7) + quad(7, 11) + quad(11, 11, up=4))
    printed = np.zeros(len(tris), bool)
    printed[[0, 1, 8, 9]] = True  # the two outer quads of the floor
    pts, vi = unroll._weld(tris)
    E = unroll._edges(vi, np.arange(len(tris)))
    got = unroll._reached(printed.copy(), printed, tris, pts, vi, E, 20.0)
    a, b = np.flatnonzero(got[:10] & (np.arange(10) < 6)), np.flatnonzero(got[6:10]) + 6
    assert got[[0, 1, 8, 9]].all() and not got[10:].any()      # not up the wall
    assert not got[2:8].all()                                    # a triangle between the two stays out
    comps = unroll._components(vi, np.flatnonzero(got))
    assert len(comps) == 2


def box(n: int = 3, size: float = 12.0) -> Surface:
    """A closed box, each side n x n quads, every triangle on its own spot of the texture."""
    cells, k = [], 0
    h = size / 2
    for axis in range(3):
        for sign in (-1.0, 1.0):
            u, v = [a for a in range(3) if a != axis]
            for i in range(n):
                for j in range(n):
                    def at(a, b):
                        p = np.zeros(3)
                        p[axis], p[u], p[v] = sign * h, -h + size * a / n, -h + size * b / n
                        return p
                    q = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]
                    if sign < 0:
                        q = q[::-1]
                    for tri in ((0, 1, 2), (0, 2, 3)):
                        ox, oy = 4 + (k % 12) * 40, 4 + (k // 12) * 40
                        px = np.array([(ox, oy), (ox + 30, oy), (ox, oy + 30)], float)
                        cells.append(Cell(px, _affine_from(px, np.array([q[t] for t in tri])), flip=False))
                        k += 1
    return Surface("box-test", cells, (TEX, TEX))


def test_patches_lay_a_print_all_over_a_closed_part_out_in_flat_pieces(printed):
    s = box()
    lay = unroll.layout(printed, s, patches=True)
    # one patch per side of the box, each seen straight on: nothing squeezed, nothing left out
    assert len(lay.pieces) == 6 and [p["tris"] for p in lay.pieces] == [18] * 6
    assert lay.kept == 0 and lay.specks == 0 and lay.covered > 0.999
    assert all(p["stretch"] > 0.99 for p in lay.pieces)
    assert lay.key != unroll.layout(printed, s).key if unroll.layout(printed, s) is not None else True
    # every triangle keeps its shape and size in the picture (one scale for the whole layout)
    a3 = np.linalg.norm(np.cross(lay.tris[:, 1] - lay.tris[:, 0], lay.tris[:, 2] - lay.tris[:, 0]), axis=1) / 2
    a2 = np.abs(unroll._signed(lay.new_px))
    assert np.ptp(a2 / a3) < 1e-6 * (a2 / a3).mean()


def test_a_patch_holds_no_face_turned_far_from_it():
    # a strip bent half a turn in 18 steps: more than one patch, and no face far off its patch's direction
    tris = []
    for i in range(18):
        a0, a1 = np.radians(10 * i), np.radians(10 * (i + 1))
        p = [np.array([10 * np.cos(a), 0.0, 10 * np.sin(a)]) for a in (a0, a1)]
        q = [p[0], p[1], p[1] + [0, 4, 0], p[0] + [0, 4, 0]]
        tris += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    tris = np.array(tris)
    _, vi = unroll._weld(tris)
    a3 = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2
    got = unroll._patches_of(vi, np.arange(len(tris)), tris, a3)
    assert len(got) > 1 and sorted(np.concatenate(got)) == list(range(len(tris)))
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    for fs in got:
        mean = n[fs].sum(0) / np.linalg.norm(n[fs].sum(0))
        assert (n[fs] @ mean).min() >= np.cos(np.radians(unroll.PATCH_CONE + unroll.PATCH_MOST)) - 1e-9


def test_a_wider_patch_angle_gives_fewer_patches(printed):
    # a tube: 16 sides, 22.5 degrees from one to the next
    s = tube(islands=False)
    few, many = unroll.layout(printed, s, patches=65), unroll.layout(printed, s, patches=25)
    assert 1 < len(few.pieces) < len(many.pieces) and few.key != many.key
    assert unroll.layout(printed, s, patches=True).key == unroll.layout(printed, s, patches=45).key
    assert unroll.patch_cone(500) == 65 and unroll.patch_cone(1) == 25 and unroll.patch_cone(None) == 0
