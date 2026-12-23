import collections

import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union

from tex2ldraw import plain
from tex2ldraw import symmetry as sm
from tex2ldraw.colors import load_ldconfig
from tex2ldraw.ldraw_lib import find_file, flatten_text
from tex2ldraw.ldraw_out import FacePlacement, PartHeader
from tex2ldraw.pipeline import Options, convert
from tex2ldraw.score import mesh_check
from tex2ldraw.surfaces import surface_for

COLORS = load_ldconfig()


def _rgba(code):
    return COLORS[code].rgb + (255,)


def _face(path, size=512, logo=True, aa=4):
    """A face, symmetric but for a blue square on the viewer's left (the asymmetric part)."""
    S = size * aa
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for cx in (S / 2 - 90 * aa, S / 2 + 90 * aa):  # eyes
        d.ellipse([cx - 30 * aa, 150 * aa, cx + 30 * aa, 230 * aa], fill=_rgba(0))
        d.ellipse([cx - 8 * aa, 165 * aa, cx + 8 * aa, 185 * aa], fill=_rgba(15))
    d.chord([S / 2 - 120 * aa, 260 * aa, S / 2 + 120 * aa, 400 * aa], 0, 180, fill=_rgba(4))  # mouth across the axis
    if logo:
        d.rectangle([60 * aa, 60 * aa, 120 * aa, 120 * aa], fill=_rgba(1))
    im.resize((size, size), Image.LANCZOS).save(path)


def _edges(lines):
    E = collections.Counter()
    for l in lines:
        t = l.split()
        if t[0] not in ("3", "4"):
            continue
        n = int(t[0])
        p = [tuple(t[2 + 3 * i:5 + 3 * i]) for i in range(n)]
        for i in range(n):
            a, b = p[i], p[(i + 1) % n]
            E[(min(a, b), max(a, b))] += 1
    return E


def test_mirror_helpers():
    a = 5
    pts = np.array([[1.0, 2.0], [7.5, 3.0]])
    assert np.array_equal(sm.mirror_pts(sm.mirror_pts(pts, a), a), pts)
    codes = np.arange(20).reshape(2, 10)
    m = sm.mirror_cols(codes, a, -1)
    assert m[0, 0] == codes[0, 9] and m[0, 4] == codes[0, 5]
    assert sm.mirror_line("3 4 1 2 3 -4 5 6 0 1 1") == "3 4 -1 2 3 4 5 6 0 1 1"
    assert sm.ref_lines("s\\xs01.dat")[1] == "1 16 0 0 0 -1 0 0 0 1 0 0 0 1 s\\xs01.dat"
    assert sm.subpart_name("3626cpx1.dat") == "s\\3626cpx1s01.dat"


def test_detect_and_force():
    codes = np.full((40, 40), 16, np.int32)
    codes[10:20, 5:15] = 4
    codes[10:20, 25:35] = 4      # mirror image of the first block about x = 20
    codes[30:34, 2:6] = 1        # one-sided: asymmetric
    match, best, best_m = sm.detect(codes, 20)
    assert best == 20 and 0.8 < match < 1
    out, zone, _, kept = sm.symmetrize(codes, 20, True)
    assert kept[30:34, 2:6].all() and not kept[30:34, 34:38].any()
    assert (zone[30:34, 2:6] == sm.ASYM_M).all() and (zone[30:34, 34:38] == sm.ASYM).all()
    # the background holding it and its mirror place stays as printed, whole: nothing cut into it
    bg = codes == 16
    assert (zone[bg] >= sm.ASYM).all()
    assert (zone[10:20, 5:15] == sm.MIRROR).all() and (zone[10:20, 25:35] == sm.MASTER).all()
    assert (out[10:20, 5:15] == 4).all()
    sym = (zone == sm.MASTER) | (zone == sm.MIRROR)
    assert (out[sym] == sm.mirror_cols(out, 20, -1)[sym]).all()


def test_kept_area_in_a_symmetric_region():
    codes = np.full((40, 40), 16, np.int32)
    codes[10:20, 5:15] = 4
    codes[10:20, 25:35] = 4
    codes[12:16, 27:31] = 1      # one-sided, inside the right block
    codes[30:34, 5:10] = 2
    codes[30:34, 30:35] = 2      # symmetric, away from it
    _, zone, _, kept = sm.symmetrize(codes, 20, True)
    # mirrored, the left block would carry the kept square's outline: both blocks stay as printed
    assert (zone[10:20, 5:15] == sm.ASYM_M).all() and (zone[10:20, 25:35] == sm.ASYM).all()
    assert (zone[30:34, 5:10] == sm.MIRROR).all() and (zone[30:34, 30:35] == sm.MASTER).all()
    # a sliver kept by score on a block's edge, whose mirror place cuts the other block, is made symmetric
    codes[12:16, 27:31] = 4
    codes[14:16, 25] = 3
    _, zone, _, kept = sm.symmetrize(codes, 20, True)
    assert not kept[14:16, 25].any() and (zone[10:20, 5:15] == sm.MIRROR).all()
    _, zone, _, kept = sm.symmetrize(codes, 20, True, fixes=[(25, 14, sm.KEEP)])  # unless kept by hand
    assert kept[14:16, 25].all() and (zone[10:20, 5:15] == sm.ASYM_M).all()
    info = sm.Symmetry(axis=20, master_right=True, match=0.9, best_axis=20, best_match=0.9,
                       adapted=0.2, kinds=["sub", "mirror", "parent", "adapt"])
    assert "20.0% of the print could not be mirrored" in info.note()
    info.kinds = ["parent", "adapt"]
    assert info.note().startswith("Nothing could be mirrored")
    info.adapted = 0.0
    assert info.note() is None


@pytest.fixture(scope="module")
def head(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("sym") / "face.png")
    _face(p)
    return convert(p, Options(symmetry=True), surface_for("head-front", p))


def test_head_mesh_is_symmetric_and_watertight(head):
    s = head.symmetry
    assert s is not None and s.axis == head.work_w // 2 and s.master_right and s.unmatched == 0
    assert s.kinds.count("sub") == s.kinds.count("mirror") > 0
    assert "parent" in s.kinds and "adapt" in s.kinds  # the logo, and the background around it
    assert s.note() is None  # only the plain background stays as printed (and a few blend pixels)
    # no outline at the logo's mirror place (texture px 392..452 x 60..120): nothing kept is mirrored
    k = head.work_w / 512
    near = [p for c in head.vectors["chains"] for p in c["pts"]
            if 380 * k < p[0] < 465 * k and 50 * k < p[1] < 130 * k]
    assert not near
    # the background stays in the part only in the cells around the logo and its mirror place:
    # elsewhere it is the half's (or plain), the cell borders cut it anyway
    from shapely.geometry import box
    logo = box(55 * k, 55 * k, 125 * k, 125 * k).union(box(387 * k, 55 * k, 457 * k, 125 * k))
    cells = head.surface.cells
    adapt = {f[2] for f, kd in zip(head.faces, s.kinds) if kd == "adapt"}
    assert adapt and all(Polygon(cells[c].poly).intersects(logo) for c in adapt)
    dom = unary_union([Polygon(c.poly).buffer(0) for c in head.surface.cells])
    mc = mesh_check(head.faces, head.work_w, head.work_h, domain=dom)
    assert mc["open_edges"] == 0 and mc["overused_edges"] == 0
    # every subpart face is on the master side, every mirror face is its exact mirror image
    sub = [f for f, k in zip(head.faces, s.kinds) if k == "sub"]
    mir = [f for f, k in zip(head.faces, s.kinds) if k == "mirror"]
    assert all((f[1][:, 0] >= s.axis - 1e-9).all() for f in sub)
    for f, g in zip(sub, mir):
        assert np.array_equal(sm.mirror_pts(f[1], s.axis)[::-1], g[1])


def test_head_files(head):
    cells = head.surface.cells
    mapper = lambda p, c: cells[c].map(p)
    sub, par = sm.side_lines(head, mapper)
    assert sub and par
    # the half sits at x >= 0
    assert all(float(v) >= 0 for l in sub for v in l.split()[2::3])
    text, n, info = sm.part_files([("Front", sub)], [("Front", par)], ["1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\3626cs01.dat"],
                                  name="3626cpx1.dat", header=PartHeader(author="Test"), title="Minifig Head with Pattern")
    assert info["name"] == "s\\3626cpx1s01.dat"
    assert "1 16 0 0 0 -1 0 0 0 1 0 0 0 1 s\\3626cpx1s01.dat" in text
    st = info["text"].splitlines()
    assert st[0] == "0 ~Minifig Head with Pattern - Half" and "0 !LDRAW_ORG Unofficial_Subpart" in st
    assert not any(l.startswith("0 !CATEGORY") or l.startswith("0 !KEYWORDS") for l in st)
    assert n == len(par) + 2 * len(sub)
    # The cells no print touches are primitives in the part, none of them in the half.
    s = head.symmetry
    blank = {f[2] for f, k in zip(head.faces, s.kinds) if k == "plain"}
    covered, prim_lines = plain.head_prims(head.surface, blank)
    assert prim_lines and covered and covered <= blank and set(prim_lines) <= set(par)
    assert not any(f[2] in blank for f, k in zip(head.faces, s.kinds) if k in ("sub", "mirror"))
    # Written coordinates: the half, its mirror, the part's faces and what the primitives
    # stand for meet at every edge.
    from tex2ldraw.ldraw_out import face_lines
    under = face_lines([f for f in head.faces if f[2] in covered], mapper)
    E = _edges(sub + [sm.mirror_line(l) for l in sub] + par + under)
    assert max(E.values()) == 2
    once = sum(1 for v in E.values() if v == 1)
    assert once == sum(1 for v in _edges(plain_lines(head)).values() if v == 1)


def _have_library():
    try:
        return find_file("1-16cyli.dat") is not None
    except Exception:  # noqa: BLE001 - no library set up
        return False


def _tri_area(t):
    return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


@pytest.mark.skipif(not _have_library(), reason="needs the LDraw library")
def test_head_primitives_cover_the_cells():
    for side in ("front", "back"):
        surf = surface_for(f"head-{side}").scaled(800, 800).merged()
        covered, lines = plain.head_prims(surf, set(range(len(surf.cells))))
        # releases #35: one 1-4cyli a quarter and four t04o6250, only mirrored or turned by quarters
        assert covered == set(range(len(surf.cells))) and len(lines) == 6
        assert all(abs(float(v)) in (0, 13, 8, 6.4) for l in lines for v in l.split()[5:14]), lines
        f = flatten_text("0 BFC CERTIFY CCW\n" + "\n".join(lines))
        V = f.tris.reshape(-1, 3)
        corners = np.vstack([c.map(np.asarray(c.poly, float)) for c in surf.cells])
        assert max(np.linalg.norm(V - p, axis=1).min() for p in corners) < 1e-3
        cells = sum(_tri_area(np.array([[q[0], q[k], q[k + 1]] for k in range(1, len(q) - 1)]))
                    for q in (c.map(np.asarray(c.poly, float)) for c in surf.cells))
        assert abs(_tri_area(f.tris) - cells) < 1e-2
        # one cell printed: its segment's column stays faces, the rest is still primitives
        covered, lines = plain.head_prims(surf, set(range(1, len(surf.cells))))
        assert 0 not in covered and len(covered) < len(surf.cells) - 1 and len(lines) == 6


def test_head_primitives_start_or_end_on_a_quarter():
    # releases #35: a 1-16 piece at 0..1 or 3..4 of a quarter, a 1-8 piece at 0..2 or 2..4; other
    # plain segments keep their faces
    tile = lambda segs: [(j, n) for j, n, _ in plain._tile(set(segs), plain.CYLI)]
    assert tile(range(16)) == [(0, 4), (4, 4), (8, 4), (12, 4)]
    assert tile([1, 2, 3]) == [(2, 2)]                # 1 can't be a piece on its own
    assert tile([3, 4]) == [(3, 1), (4, 1)]
    assert tile([1, 2]) == []
    assert tile([5, 6, 7, 8, 9]) == [(6, 2), (8, 2)]
    line = plain._placed(4, 13, 13, 3, 1, "1-16cyli.dat")  # mirrored: 3..4 of the first quarter
    assert line == "1 16 0 4 0 0 0 13 0 13 0 13 0 0 1-16cyli.dat"


@pytest.mark.skipif(not _have_library(), reason="needs the LDraw library")
def test_head_written_covers_the_side_once(head, tmp_path):
    cells = head.surface.cells
    sub, par = sm.side_lines(head, lambda p, c: cells[c].map(p))
    text, _, info = sm.part_files([("Front", sub)], [("Front", par)], [], name="x.dat",
                                  header=PartHeader(author="Test"), title="x", out_dir=str(tmp_path))
    sm.write_files(str(tmp_path), [(info["name"], info["text"])])
    got = _tri_area(flatten_text(text, extra_dirs=(str(tmp_path),)).tris)
    want = sum(_tri_area(np.array([[q[0], q[k], q[k + 1]] for k in range(1, len(q) - 1)]))
               for q in (cells[f[2]].map(f[1]) for f in head.faces))
    assert abs(got - want) < 1e-3 * want


def plain_lines(res):
    """The face lines of the same faces written as one part (no subpart), for the outline count."""
    cells = res.surface.cells
    from tex2ldraw.ldraw_out import face_lines
    return face_lines(res.faces, lambda p, c: cells[c].map(p))


def test_flat_tile(tmp_path):
    p = str(tmp_path / "tile.png")
    _face(p, size=256, logo=False)
    res = convert(p, Options(symmetry=True))
    s = res.symmetry
    assert s.master_right and "parent" not in s.kinds and s.kinds.count("sub") > 0
    sub, par = sm.side_lines(res, sm.flat_mapper(res, FacePlacement.tile_top(2, 2)))
    # the margins round the print are plain cells: a few quads in the part, not in the half
    assert sub and par and len(par) <= 8 and all(l.startswith("4 16 ") for l in par)
    assert "plain" in s.kinds
    E = _edges(sub + [sm.mirror_line(l) for l in sub] + par)
    assert max(E.values()) == 2


def test_off_by_default(tmp_path):
    p = str(tmp_path / "tile.png")
    _face(p, size=128)
    res = convert(p, Options())
    assert res.symmetry is None and res.mirror_match < 0.5  # at this size only the logo is left


def test_mirror_match_without_symmetry(tmp_path):
    p = str(tmp_path / "face.png")
    _face(p, logo=False)
    res = convert(p, Options(), surface_for("head-front", p))
    assert res.symmetry is None and res.mirror_match > 0.95


def test_region_fixes():
    codes = np.full((40, 40), 16, np.int32)
    codes[10:20, 5:15] = 4
    codes[10:20, 25:35] = 4
    codes[30:34, 2:6] = 1        # asymmetric by score
    # keep a symmetric block as printed; force the one-sided one symmetric
    out, zone, fixes, _ = sm.symmetrize(codes, 20, True, fixes=[(30, 15, sm.KEEP), (3, 31, sm.KEEP), (3, 31, sm.FORCE)])
    assert len(fixes) == 2 and fixes[-1][2] == sm.FORCE  # one per region, the last one wins
    assert (zone[10:20, 25:35] == sm.ASYM).all() and (zone[10:20, 5:15] == sm.ASYM_M).all()
    assert (zone[30:34, 2:6] == sm.MIRROR).all()
    assert (out[30:34, 2:6] == 16).all()  # the master side has nothing there


def test_fixes_through_pipeline(tmp_path):
    p = str(tmp_path / "face.png")
    _face(p)
    surf = surface_for("head-front", p)
    plain = convert(p, Options(symmetry=True), surf)
    # the logo (viewer's left, around texture px 90, 90) made symmetric: nothing stays in the part
    W = plain.work_w / 512
    res = convert(p, Options(symmetry=True, sym_fix=[(90 * W, 90 * W, "force")]), surf)
    def logo_faces(r):  # faces kept in the part around the logo or its mirror place (texture y 60..120)
        return [f for f, k in zip(r.faces, r.symmetry.kinds) if k in ("parent", "adapt") and f[1][:, 1].mean() < 130 * W]
    assert res.symmetry.fixes and logo_faces(plain) and not logo_faces(res)
    dom = unary_union([Polygon(c.poly).buffer(0) for c in res.surface.cells])
    assert mesh_check(res.faces, res.work_w, res.work_h, domain=dom)["open_edges"] == 0


def test_subpart_number(tmp_path, monkeypatch):
    import tex2ldraw.ldraw_lib as lib
    monkeypatch.setattr(lib, "find_file", lambda name, *a, **k: "x" if name in ("s\\3626cpx1s01.dat", "s\\3626cpx1s02.dat") else None)
    assert sm.subpart_name("3626cpx1.dat") == "s\\3626cpx1s03.dat"  # the library has s01 and s02
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "3626cpx1s01.dat").write_text("0 ~x\n")
    assert sm.subpart_name("3626cpx1.dat", str(tmp_path)) == "s\\3626cpx1s01.dat"  # saved here before: kept


def test_mirror_half_keeps_one_side_for_the_subpart():
    # Mirror print: the kept side's lines go into the subpart (drawn again mirrored at x = 0), the
    # other side's are left out, ones across the middle stay in the part
    from tex2ldraw.symmetry import mirror_half
    right = "3 4 1 0 0 5 0 0 5 0 5"
    left = "3 1 -1 0 0 -5 0 0 -5 0 5"
    across = "4 2 -1 0 0 1 0 0 1 0 5 -1 0 5"
    on_it = "2 24 0 0 0 0 0 5"
    comment = "0 // a note"
    sub, stay = mirror_half([right, left, across, on_it, comment], 1)
    assert sub == [right] and stay == [across, on_it, comment]
    sub, stay = mirror_half([right, left, across, on_it, comment], -1)
    assert sub == [left] and stay == [across, on_it, comment]


def test_mirror_half_needs_the_part_alike_on_both_sides():
    import pytest
    from tex2ldraw.symmetry import mirror_half
    a = [[1, 0, 0], [5, 0, 0], [5, 0, 5]]
    twin = [[-1, 0, 0], [-5, 0, 0], [-5, 0, 5]]
    other = [[-1, 0, 0], [-7, 0, 0], [-7, 0, 9]]
    line = "3 4 1 0 0 5 0 0 5 0 5"
    assert mirror_half([line], 1, [a, twin])[0] == [line]
    with pytest.raises(ValueError, match="not the same on both sides"):
        mirror_half([line], 1, [a, other])


def test_a_cut_near_a_cells_border_goes_on_it():
    """A cut a hair from the head's own row left a strip a hair high all round it (#76)."""
    mask = np.zeros((1200, 100), bool)
    mask[302:400] = True
    assert plain.kept_rows(mask) == [300, 402]
    assert plain.kept_rows(mask, [296.3, 404.5]) == [296.3, 404.5]
    assert plain.kept_rows(mask, [301.0, 401.0]) == [301.0, 401.0]
    assert plain.kept_rows(mask, [280.0, 303.0, 398.0, 420.0]) == [300, 402]  # too far, or through what is kept
    mask[410:500] = True  # two kept areas with a hair between them are one
    assert plain.kept_rows(mask) == [300, 502]
    cell = np.array([[0, 5.5], [10, 5.5], [10, 20], [0, 30]])
    assert plain.level_edges([cell]) == [5.5]


def test_no_strips_beside_a_heads_rows(tmp_path):
    """A mark on one side only, ending just past a row of the head."""
    surf = surface_for("head-front")
    size = 800
    rows = plain.level_edges(c.poly for c in surf.scaled(size, size).cells)
    row = min(rows, key=lambda y: abs(y - size * 0.26))
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for x0 in (300, 460):
        d.rectangle([x0, 420, x0 + 39, 460], fill=_rgba(0))
    d.rectangle([250, int(row) + 4, 300, int(row) + 60], fill=_rgba(4))
    img.save(tmp_path / "m.png")
    res = convert(str(tmp_path / "m.png"), Options(target_size=size, symmetry=True, scale=100), surf)
    assert "parent" in res.symmetry.kinds and "sub" in res.symmetry.kinds
    heights = [np.ptp(np.asarray(c.poly)[:, 1]) for c in res.surface.cells]
    assert min(heights) > plain.NEAR * size
