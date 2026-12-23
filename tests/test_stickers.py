"""Stickers: sheets in the set model, sheet.json, and flat sticker parts."""
import copy
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from tex2ldraw import builder_app, lego, lego_model, project, stickers
from tex2ldraw.builder_app import Mesh
from tex2ldraw.colors import load_ldconfig
from tex2ldraw.pipeline import Options, convert
from tex2ldraw.score import mesh_check
from shapely.geometry import Polygon

COLORS = load_ldconfig()


@pytest.fixture(autouse=True)
def no_backs(monkeypatch):
    """No LDraw sticker backs unless a test gives a library of its own (with_backs)."""
    monkeypatch.setattr(stickers, "_backs", lambda: ("", frozenset()))


# A sheet whose one sticker is on the side of a 2 x 4 brick.
SHEET = lego_model.StickerSheet("1036865", "B", "6480908", [("VX1040223", "A")], [
    lego_model.Sticker(2, "107614_2", "B", "1003571", "B", [lego_model.StickerPlacement(
        brick="sticker-brick-1", host="host-1", host_design="3001", host_revision="N", host_material="21",
        bone="0,1,0,-1,0,0,0,0,1,11,3,2", host_bone="0,0,1,0,1,0,-1,0,0,10,2,3", instructions="VX1040223")])])


def test_relative_transform_takes_the_sticker_into_its_parts_frame():
    p = SHEET.stickers[0].placements[0]
    R, t = builder_app._relative(p.bone, p.host_bone)
    Rs, ts = builder_app._matrix(p.bone)
    Rh, th = builder_app._matrix(p.host_bone)
    pts = np.array([[0.0, 0, 0], [1, 0.01, 0], [0, 0, 1]])
    # the same world point either way: sticker -> world, or sticker -> part -> world
    assert np.allclose(pts @ Rs + ts, (pts @ R + t) @ Rh + th)


def test_bend_tells_flat_from_formed():
    flat = np.array([[x, 0.01, z] for x in (-1, 0, 1) for z in (-0.4, 0.4)])
    assert builder_app._bend(flat) < builder_app.FLAT_BEND
    bent = flat.copy()
    bent[bent[:, 0] > 0.5, 1] -= 0.3  # folded over an edge
    assert builder_app._bend(bent) > builder_app.FLAT_BEND


def test_letters():
    assert [stickers.letters(n) for n in (1, 2, 26, 27, 28)] == ["a", "b", "z", "aa", "ab"]


# -- a sheet folder as import_sticker_sheet writes it -------------------------
def _rgba(code):
    return COLORS[code].rgb + (255,)


def _sheet(tmp_path, transparent_corners=True, half=(1.5, 0.4)):
    """A 3.0 x 0.8 LDD sticker (like 60423's 1003571; half its x, z size given) whose texture
    leaves 3 % margins, as LEGO's do."""
    folder = tmp_path / "6480908"
    folder.mkdir()
    W, H = 512, 160
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0) if transparent_corners else _rgba(4))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([int(0.03 * W), int(0.1 * H), int(0.97 * W), int(0.9 * H)], radius=12, fill=_rgba(4))
    d.rectangle([60, 20, 160, 60], fill=_rgba(15))  # top left
    im.save(folder / "107614_2.png")
    # the shape: a rectangle with cut corners, u along +x, v along -z, inside the margins
    x0, x1, z0, z1 = -half[0], half[0], -half[1], half[1]
    c = 0.05
    ring = [(x0 + c, z0), (x1 - c, z0), (x1, z0 + c), (x1, z1 - c), (x1 - c, z1), (x0 + c, z1), (x0, z1 - c), (x0, z0 + c)]
    v = [[x, 0.0, z] for x, z in ring] + [[0.0, 0.0, 0.0]]
    f = [[8, i, (i + 1) % 8] for i in range(8)]
    u = lambda x: 0.03 + 0.94 * (x - x0) / (x1 - x0)
    w = lambda z: 0.9 - 0.8 * (z - z0) / (z1 - z0)
    vt = [[u(x), w(z)] for x, _, z in v]
    sheet = {"sheet": "1036865", "revision": "B", "element": "6480908", "sets": ["60423"],
             "stickers": [{"index": 2, "texture": "107614_2.png", "shape": "1003571", "rotation": 0,
                           "mesh": {"v": v, "vt": vt, "f": f}, "placements": []}]}
    (folder / "sheet.json").write_text(json.dumps(sheet))
    return folder


def test_find_and_names(tmp_path):
    folder = _sheet(tmp_path)
    info = stickers.find(str(folder / "107614_2.png"))
    assert info is not None and info.index == 2 and info.element == "6480908"
    assert info.name == "6480908b.dat" and info.design == "sticker-6480908"
    assert np.allclose(info.size(), (75, 20))
    assert info.title() == "Sticker  1.0 x  3.8 with Pattern"
    assert info.keywords("10107614") == ["0 !KEYWORDS Set 60423, Rebrickable 10107614"]
    assert stickers.find(str(tmp_path / "1000023_0_VME_11003626_2DP_Front_1.png")) is None
    assert set(stickers.sheet_textures(str(tmp_path))) == {"107614_2.png"}


def _polys(text, code=None):
    out = []
    for line in text.splitlines():
        t = line.split()
        if t and t[0] in ("3", "4") and (code is None or t[1] == str(code)):
            out.append(np.array(t[2:], float).reshape(-1, 3))
    return out


def _seen_from(p):
    """The direction a face is seen from with BFC CERTIFY CCW (as parts are written)."""
    n = np.cross(p[1] - p[0], p[2] - p[0])
    return n / np.linalg.norm(n)


def test_flat_sticker_part(tmp_path):
    folder = _sheet(tmp_path)
    path = str(folder / "107614_2.png")
    info = stickers.find(path)
    w, h = Image.open(path).size
    res = convert(path, Options(colors=2), stickers.surface(info, w, h))
    # the print covers the whole outline, crack-free
    chk = mesh_check(res.faces, res.work_w, res.work_h, domain=Polygon(res.surface.cells[0].poly).buffer(0))
    assert chk["open_edges"] == 0 and chk["overused_edges"] == 0 and abs(chk["area_ratio"] - 1) < 1e-6
    text, n = stickers.part_text(res.faces, res.surface, info, rebrickable="10107614")
    assert text.startswith("0 Sticker  1.0 x  3.8 with Pattern\n0 Name: 6480908b.dat\n")
    assert "0 !KEYWORDS Set 60423, Rebrickable 10107614" in text and "0 BFC CERTIFY CCW" in text
    print_lines = text.split("0 // Print\n")[1]
    print_lines = [l for l in print_lines.splitlines() if l[:1] in ("3", "4")]
    top = _polys("\n".join(print_lines))
    assert n == len(top) and {4, 15} <= {int(l.split()[1]) for l in print_lines}
    pts = np.concatenate(top)
    assert np.allclose(pts[:, 1], -0.25)
    # 75 x 20 LDU, centred like LEGO's shape; the image's top edge is at the back (+Z), left at -X
    assert np.allclose([pts[:, 0].min(), pts[:, 0].max(), pts[:, 2].min(), pts[:, 2].max()], [-37.5, 37.5, -10, 10], atol=0.01)
    assert all(_seen_from(p) @ [0, -1, 0] > 0.99 for p in top)  # seen from above
    white = [p for p, l in zip(top, print_lines) if l.split()[1] == "15"]
    wx = np.concatenate(white)
    assert wx[:, 0].max() < 0 and wx[:, 2].min() > 0  # the white box is top-left in the image
    body = _polys(text.split("0 // Sticker body\n")[1].split("0 // Print")[0], 16)
    bottom = [p for p in body if np.allclose(p[:, 1], 0)]
    sides = [p for p in body if not np.allclose(p[:, 1], 0)]
    assert bottom and all(_seen_from(p) @ [0, 1, 0] > 0.99 for p in bottom)
    assert abs(sum(Polygon(p[:, [0, 2]]).area for p in bottom) - Polygon(pts[:, [0, 2]]).convex_hull.area) < 1
    assert len(sides) == 8
    for p in sides:  # each side faces away from the middle
        mid = p.mean(0)
        assert _seen_from(p) @ (mid * [1, 0, 1]) > 0
        assert {round(y, 3) for y in p[:, 1]} == {0.0, -0.25}


def test_sheet_json_round_trip_with_import(tmp_path, monkeypatch):
    """import_sticker_sheet writes textures and placements from a read bundle (no network)."""
    monkeypatch.setattr(builder_app, "root", lambda: str(tmp_path))
    sh = copy.deepcopy(SHEET)
    shape = Mesh("1003571", np.array([[-1.5, 0, -0.4], [1.5, 0, -0.4], [1.5, 0, 0.4], [-1.5, 0, 0.4]]),
                 np.array([[0.03, 0.1], [0.97, 0.1], [0.97, 0.9], [0.03, 0.9]]), np.array([[0, 1, 2], [0, 2, 3]]))
    placed = Mesh("sticker-brick-1", shape.v + [0, 0.01, 0], shape.vt, shape.f)
    png = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
    import io
    b = io.BytesIO()
    png.save(b, "PNG")
    bundle = builder_app.SheetBundle({"107614_2": b.getvalue()}, {"1003571": shape}, {"sticker-brick-1": placed}, {2: 90})
    monkeypatch.setattr(lego, "sheet_ref", lambda *a: ("60423_VX1040223_1036865", "A_B"))
    monkeypatch.setattr(lego, "sticker_sheet", lambda *a: bundle)
    monkeypatch.setattr(builder_app, "import_brick", lambda *a, **k: None)  # the brick it is on
    r = builder_app.import_sticker_sheet("60423", sh)
    assert r["errors"] == [] and r["textures"] == ["107614_2.png"] and r["sticker"]
    assert builder_app.sheet_have(sh)
    data = json.loads((tmp_path / "stickers" / "6480908" / "sheet.json").read_text())
    st, = data["stickers"]
    assert (st["index"], st["shape"], st["rotation"], data["sets"]) == (2, "1003571", 90, ["60423"])
    p, = st["placements"]
    assert p["host"] == "3001" and p["flat"] and p["mesh"]["v"][0][1] == 0.01
    # fetched again (another set's model, say): one sticker, its placements not doubled
    builder_app.import_sticker_sheet("60423", sh)
    data = json.loads((tmp_path / "stickers" / "6480908" / "sheet.json").read_text())
    assert len(data["stickers"]) == 1 and len(data["stickers"][0]["placements"]) == 1


def test_project_takes_a_stickers_design_from_its_info(tmp_path):
    p = project.Project.open(str(tmp_path), create=True)
    keys = p.add_textures(["107614_2.png"], {"element": "6480908", "name": "Sticker 2 of Sheet",
                                             "design": "sticker-6480908"})
    it = p.item(keys[0])
    assert (it["key"], it["design"], it["element"]) == ("107614_2", "sticker-6480908", "6480908")


# -- on the part: poses, formed stickers, shortcuts ------------------------------------
import os  # noqa: E402

import pytest  # noqa: E402

from tex2ldraw import geomdump  # noqa: E402
from tex2ldraw.ldraw_lib import find_file, flatten_text  # noqa: E402

HAVE_LIB = bool(find_file("3001.dat"))
FIT0 = stickers.HostFit("3001", "3001", np.eye(3), np.zeros(3), 0.0, "on 3001.dat")


def _placement(R=np.eye(3), t=(0, 0, 0), **kw):
    return {"set": "60423", "brick": kw.pop("brick", "b1"), "host_part": kw.pop("host_part", "h1"),
            "host": "3001", "R": np.asarray(R, float).tolist(), "t": list(t), "flat": True, "mesh": None, **kw}


def test_a_flat_sticker_nearly_in_the_middle_of_its_face_is_put_there(monkeypatch, tmp_path):
    # a 2 x 4 tile's top (40 x 80 LDU at y = 0), and a sticker 36 x 76 half an LDU off its middle
    host = np.array([[[-20, 0, -40], [20, 0, -40], [20, 0, 40]], [[-20, 0, -40], [20, 0, 40], [-20, 0, 40]]], float)
    monkeypatch.setattr(stickers, "_host_tris", lambda part, lib: host)
    monkeypatch.setattr("tex2ldraw.config.ldraw_dir", lambda: str(tmp_path))
    xz = np.array([[-18, -38], [18, -38], [18, 38], [-18, 38]], float)
    seat = lambda c: stickers._seated("87079", np.eye(3).tobytes(), np.array(c, float).tobytes(), xz.tobytes())
    M, c = seat([0.0003, 0, -0.5008])
    assert np.allclose(M, np.eye(3)) and np.allclose(c, 0, atol=1e-9)
    assert np.allclose(seat([0, 0, -5])[1], [0, 0, -5])  # meant to be off the middle: left there


def test_a_stickers_title_has_the_size_of_its_ldraw_back(tmp_path, monkeypatch):
    info = stickers.find(str(_sheet(tmp_path) / "107614_2.png"))
    assert info.title() == "Sticker  1.0 x  3.8 with Pattern"  # no back: its own size
    monkeypatch.setattr(stickers, "surface", lambda *a, **k: type("S", (), {"extra": {"back": "s\\stickerback010x040.dat (shape 99% the same)"}})())
    assert info.title() == "Sticker  1.0 x  4.0 with Pattern"


def test_pose_puts_the_stickers_underside_where_the_model_has_it():
    # the sticker turned to stand on the brick's front: its +y (out of the part) along LDD +z,
    # 0.5 LDD units (12.5 LDU) up
    R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # rows: where x, y, z go
    p = _placement(R, (0.0, 0.5, 0.8))
    M, c = stickers.pose(p, FIT0)
    P = np.array([[0, 0, 0], [0, -0.25, 0], [10, 0, 0]], float)  # centre, its top, a point along x
    L = P @ M + c
    assert np.allclose(L[0], [0, -12.5, -20])  # LDD (0, 0.5, 0.8) in LDraw axes
    assert np.allclose(L[1] - L[0], [0, 0, -0.25])  # its top faces LDD +z = LDraw -Z (the front)
    assert np.allclose(L[2] - L[0], [10, 0, 0])
    assert np.isclose(np.linalg.det(M), 1)
    line = stickers.ref_line(M, c, "6480908b.dat")
    t = line.split()
    assert t[:2] == ["1", "16"] and t[-1] == "6480908b.dat"
    A = np.array(t[5:14], float).reshape(3, 3)
    assert np.allclose(np.array(t[2:5], float) + P @ A.T, L, atol=1e-3)  # what an LDraw reader computes


def _folded(n=7):
    """A 3.0 x 0.8 LDD sticker as LEGO places it over an edge: flat up to x = 0.5, then folded
    straight down, raised 0.01 off the part; UVs as the flat shape's."""
    v, vt = [], []
    for s in np.linspace(-1.5, 1.5, n):
        for z in (-0.4, 0.4):
            v.append([s, 0.01, z] if s <= 0.5 else [0.5, 0.01 - (s - 0.5), z])
            vt.append([0.03 + 0.94 * (s + 1.5) / 3, 0.9 - 0.8 * (z + 0.4) / 0.8])
    f = []
    for i in range(n - 1):
        a, b, c, d = 2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1
        f += [[a, b, c], [a, c, d]]
    return {"v": v, "vt": vt, "f": f}


def test_formed_sticker_follows_ldraws_part_where_legos_is_off_it(monkeypatch, tmp_path):
    # LDraw's part bulges 0.5 LDU over LEGO's in the middle: a roof with its ridge along z at x = 0
    host = np.array([[[-50, 0, -20], [0, -0.5, -20], [0, -0.5, 20]], [[-50, 0, -20], [0, -0.5, 20], [-50, 0, 20]],
                     [[0, -0.5, -20], [50, 0, -20], [50, 0, 20]], [[0, -0.5, -20], [50, 0, 20], [0, -0.5, 20]]], float)
    monkeypatch.setattr(stickers, "_host_tris", lambda part, lib: host)
    monkeypatch.setattr("tex2ldraw.config.ldraw_dir", lambda: str(tmp_path))
    x = np.linspace(-37.5, 37.5, 7)
    top = np.array([[a, -0.25, z] for a in x for z in (-10.0, 10.0)])  # LEGO's: flat, 0.25 over y = 0
    vn = np.tile([0.0, -1.0, 0.0], (len(top), 1))
    f = np.array([t for i in range(6) for t in ([2 * i, 2 * i + 2, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 1])])
    assert (top[:, 1] > -0.5 * (1 - np.abs(top[:, 0]) / 50)).any()  # some of it under LDraw's surface
    new, bottom = stickers._onto_host(top, vn, f, "3001")
    roof = lambda P: -0.5 * (1 - np.abs(P[:, 0]) / 50)  # the part's y at x
    assert np.allclose(bottom[:, 1], roof(bottom), atol=1e-3)  # the underside lies on the part
    assert np.allclose(new[:, [0, 2]], top[:, [0, 2]])
    cen = new[f].mean(1)
    assert (cen[:, 1] < roof(cen) - 0.04).all() and (new[:, 1] > roof(new) - 0.36).all()  # the top clears it everywhere


def test_formed_names_share_one_file_per_forming(tmp_path):
    info = stickers.find(str(_sheet(tmp_path) / "107614_2.png"))
    bent = dict(flat=False, mesh=_folded())
    info.sticker["placements"] = [_placement(brick="b1", **bent), _placement(brick="b2", host_part="h2", **bent),
                                  _placement(brick="b3", t=(0, 1, 0), **bent), _placement(brick="b4")]
    assert stickers.formed_names(info) == {"b1": "6480908bc01.dat", "b2": "6480908bc01.dat",
                                           "b3": "6480908bc02.dat"}
    assert [n for n, _ in stickers.formed_placements(info)] == ["6480908bc01.dat", "6480908bc02.dat"]


def test_formed_sticker(tmp_path, monkeypatch):
    monkeypatch.setattr(stickers, "_host_tris", lambda part, lib: None)  # LEGO's mesh as it is (it is not on a 3001)
    folder = _sheet(tmp_path)
    path = str(folder / "107614_2.png")
    info = stickers.find(path)
    w, h = Image.open(path).size
    p = _placement(flat=False, mesh=_folded())
    s = stickers.formed_surface(info, p, FIT0, w, h)
    assert len(s.cells) == 2  # the flat stretch and the folded one, each one cell
    res = convert(path, Options(colors=2), s)
    dom = Polygon(np.vstack([c.poly for c in res.surface.cells])).convex_hull
    chk = mesh_check(res.faces, res.work_w, res.work_h, domain=dom)
    assert chk["open_edges"] == 0 and chk["overused_edges"] == 0
    text, n = stickers.formed_text(res.faces, res.surface, info, "3001", name="6480908bc01.dat")
    assert text.startswith("0 Sticker  1.0 x  3.8 with Pattern (Formed)\n0 Name: 6480908bc01.dat")
    assert "0 !HELP 1 16 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat" in text
    top = _polys(text.split("0 // Print\n")[1].split("0 // Conditional")[0])
    assert n == len(top)
    for q in top:  # flat stretch seen from above (-Y), folded one from its side (+X)
        seen = _seen_from(q)
        assert (seen @ [1, 0, 0] > 0.99) if np.ptp(q[:, 0]) < 1e-3 else (seen @ [0, -1, 0] > 0.99)
    assert "5 24 " not in text  # a 90 degree fold is a real edge: no conditional lines on it
    body = _polys(text.split("0 // Sticker body\n")[1].split("0 // Print")[0], 16)
    # underside, the two long sides, the two ends; a side is cut where a corner of the print lies on it
    assert len(body) >= 2 * 6 + 2 * 6 + 2
    from tex2ldraw import ldraw_out
    chk = ldraw_out.mesh_check(text.splitlines())
    assert chk["open_edges"] == 0 and chk["over_edges"] == 0 and chk["tjunctions"] == 0  # print and body: one closed skin
    assert not text.endswith("\n\n")
    under = [q for q in body if len(q) == 3]
    for q in under:  # 0.25 LDU under the top, facing the part
        if np.ptp(q[:, 1]) < 1e-3 and abs(q[0, 1]) < 1:  # (the folded end's side is flat in y too, at its foot)
            assert np.allclose(q[:, 1], 0) and _seen_from(q) @ [0, 1, 0] > 0.99


def _two_on_one_part(tmp_path):
    folder = _sheet(tmp_path)
    sheet = json.loads((folder / "sheet.json").read_text())
    a = sheet["stickers"][0]
    a["placements"] = [_placement(t=(0, 0.96, 0)), _placement(brick="b2", host_part="h2", t=(0, 0.96, 0))]
    b = json.loads(json.dumps(a))
    b.update(index=3, texture="107614_3.png")
    b["placements"] = [_placement(brick="b3", t=(0, 0.5, 0.8), R=[[1, 0, 0], [0, 0, 1], [0, -1, 0]])]
    sheet["stickers"].append(b)
    (folder / "sheet.json").write_text(json.dumps(sheet))
    Image.open(folder / "107614_2.png").save(folder / "107614_3.png")
    return folder


def test_shortcuts_group_the_stickers_on_one_part(tmp_path, monkeypatch):
    folder = _two_on_one_part(tmp_path)
    monkeypatch.setattr(stickers, "host_fit", lambda design: FIT0)
    monkeypatch.setattr("tex2ldraw.autoparts.ldraw_title", lambda part: "Brick  2 x  4")
    others = stickers.sheet_textures(str(tmp_path))
    info = others["107614_2.png"]
    scs = stickers.shortcuts(info, others)
    # part h1 has stickers b and c; h2 only b
    assert [sc["stickers"] for sc in scs] == [["6480908b.dat", "6480908c.dat"], ["6480908b.dat"]]
    assert scs[0]["lines"][0] == "1 16 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat"
    # saved under another name: the shortcut points there
    assert stickers.shortcuts(info, others, {"6480908b.dat": "tickets.dat"})[1]["stickers"] == ["tickets.dat"]
    out = tmp_path / "out"
    out.mkdir()
    name = stickers.shortcut_name(scs[0], str(out), {"3001d01.dat"} if not HAVE_LIB else set())
    text = stickers.shortcut_text(scs[0], name)
    assert text.startswith(f"0 Brick  2 x  4 with Stickers\n0 Name: {name}\n0 !LDRAW_ORG Unofficial_Shortcut")
    assert "0 !CATEGORY Sticker Shortcut" in text and "0 !KEYWORDS Set 60423" in text
    (out / name).write_text(text)
    assert stickers.shortcut_name(scs[0], str(out)) == name  # saved again: the same number
    other = stickers.shortcut_name(scs[1], str(out), {name})
    assert other != name and other.startswith("3001d")


def test_extra_parts_say_what_is_missing(tmp_path, monkeypatch):
    folder = _two_on_one_part(tmp_path)
    monkeypatch.setattr(stickers, "host_fit", lambda design: FIT0)
    others = stickers.sheet_textures(str(tmp_path))
    info = others["107614_2.png"]
    out = tmp_path / "out"
    out.mkdir()
    path = str(folder / "107614_2.png")
    w, h = Image.open(path).size
    extras = stickers.extra_parts(info, lambda s: convert(path, Options(colors=2), s), (w, h), others=others,
                                  out_dir=str(out), name="6480908b.dat")
    assert [x["kind"] for x in extras] == ["shortcut", "shortcut"]
    assert extras[0]["needs"] == ["6480908c.dat"] and extras[1]["needs"] == []
    assert extras[0]["name"] != extras[1]["name"]
    monkeypatch.setattr(stickers, "host_fit", lambda design: stickers.HostFit(design, None, np.eye(3), np.zeros(3),
                                                                              9.0, "3001.dat fits badly"))
    extras = stickers.extra_parts(info, lambda s: None, (w, h), others=others, out_dir=str(out))
    assert extras and all("error" in x for x in extras)


@pytest.mark.skipif(not HAVE_LIB, reason="needs the LDraw library")
def test_shortcut_flattens_with_the_sticker_on_the_part(tmp_path, monkeypatch):
    folder = _two_on_one_part(tmp_path)
    monkeypatch.setattr(stickers, "host_fit", lambda design: FIT0)
    others = stickers.sheet_textures(str(tmp_path))
    path = str(folder / "107614_3.png")
    info = others["107614_3.png"]
    w, h = Image.open(path).size
    res = convert(path, Options(colors=2), stickers.surface(info, w, h))
    text, _ = stickers.part_text(res.faces, res.surface, info)
    (tmp_path / info.name).write_text(text)
    sc = stickers.shortcuts(info, others)[0]
    flat = flatten_text(stickers.shortcut_text(sc, "3001d99.dat"), extra_dirs=(str(tmp_path),))
    printed = flat.tris[flat.tri_colors == 4].reshape(-1, 3)
    # sticker 3 stands on the brick's front (z = -20), centred 12.5 LDU down, its print 0.25 out
    assert np.allclose(printed[:, 2], -20.25, atol=1e-3)
    assert printed[:, 1].min() > -23 and printed[:, 1].max() < -2


SAMPLES = os.path.join(os.path.dirname(__file__), "..", "samples", "GeomDump")  # LEGO's meshes, not part of this repo


@pytest.mark.skipif(not find_file("3069b.dat") or not os.path.isdir(SAMPLES), reason="needs the LDraw library and samples/")
def test_part_fit_is_the_fit_part_mesh_uses():
    R, t, res = geomdump.part_fit("3069", "3069b.dat", SAMPLES)
    moved, res2 = geomdump.part_mesh("3069", "3069b.dat", SAMPLES)
    raw = geomdump.load_obj(geomdump.obj_path("3069", SAMPLES))
    assert res == res2
    for k, m in raw.items():
        assert np.allclose(m.tris @ R.T + t, moved[k].tris)


def test_host_fit_without_an_obj(monkeypatch, tmp_path):
    from tex2ldraw import config
    monkeypatch.setattr(config, "geomdump_dir", lambda: str(tmp_path))
    monkeypatch.setattr(config, "builder_dir", lambda: str(tmp_path / "b"))
    fit = stickers.host_fit("99999")
    assert fit.part is None and "no OBJ" in fit.reason


# -- LDraw's sticker backs (fixture library, not the real one) ---------------------------
from tex2ldraw import ldraw_lib  # noqa: E402


def _q(*pts):
    return "4 16 " + " ".join(stickers._fmt(c) for p in pts for c in p)


def _flat_back_text(title, ring):
    """A flat back: the underside (y = 0) as a fan, the sides up to y = -0.25."""
    ring = [np.array([x, 0.0, z]) for x, z in ring]
    mid = np.mean(ring, 0)
    lines = [f"0 ~Sticker Back  {title}", "0 BFC CERTIFY CCW"]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        lines.append("3 16 " + " ".join(stickers._fmt(c) for p in (mid, b, a) for c in p))
        lines.append(_q(a, b, b - [0, 0.25, 0], a - [0, 0.25, 0]))
    return "\n".join(lines) + "\n"


def _fold_back_text(R, flat_to=12.25, drop=25.0):
    """A formed back for a 3001 (in its file turned by R: the file's points are the part's @ R.T):
    flat from x = -37.5 to flat_to at y = 0, then straight down drop LDU, z +-10, with its sides."""
    under = [[(-37.5, 0, -10), (flat_to, 0, -10), (flat_to, 0, 10), (-37.5, 0, 10)],
             [(flat_to, 0, -10), (flat_to, drop, -10), (flat_to, drop, 10), (flat_to, 0, 10)]]
    t = flat_to + 0.25
    sides = [[(-37.5, 0, -10), (-37.5, 0, 10), (-37.5, -0.25, 10), (-37.5, -0.25, -10)],
             [(flat_to, drop, -10), (flat_to, drop, 10), (t, drop, 10), (t, drop, -10)]]
    for z in (-10, 10):
        sides += [[(-37.5, 0, z), (flat_to, 0, z), (t, -0.25, z), (-37.5, -0.25, z)],
                  [(flat_to, 0, z), (flat_to, drop, z), (t, drop, z), (t, -0.25, z)]]
    lines = ["0 ~Sticker Back  1.0 x  3.8 (Formed)", "0 BFC CERTIFY CCW"]
    lines += [_q(*(np.array(q, float) @ R.T)) for q in under + sides]
    return "\n".join(lines) + "\n"


@pytest.fixture
def with_backs(tmp_path, monkeypatch):
    """Writes backs ({name: text}) into a fixture library and makes it the one backs come from."""
    lib = tmp_path / "ldraw"
    (lib / "parts" / "s").mkdir(parents=True)

    def write(files):
        for n, text in files.items():
            (lib / "parts" / "s" / n).write_text(text)
        names = ldraw_lib.sticker_backs.__wrapped__(str(lib))
        monkeypatch.setattr(stickers, "_backs", lambda: (str(lib), names))
        return str(lib)
    return write


def _rounded(w, d, r=1.5, n=4):
    """A w x d rectangle with r round corners, as the backs' 1-4chrd corners are (n steps a corner)."""
    out = []
    for cx, cz, a0 in ((w / 2 - r, d / 2 - r, 0), (-w / 2 + r, d / 2 - r, 90), (-w / 2 + r, -d / 2 + r, 180),
                       (w / 2 - r, -d / 2 + r, 270)):
        for a in np.radians(a0 + np.linspace(0, 90, n + 1)):
            out.append((cx + r * np.cos(a), cz + r * np.sin(a)))
    return out


def test_sticker_backs_lists_the_back_files_only(with_backs):
    lib = with_backs({"stickerback008x041.dat": "0 ~Sticker Back\n", "stickerback010x033a.dat": "0 x\n",
                      "93273b01.dat": "0 ~Sticker Back\n", "93273s01.dat": "0 x\n", "stickerback8x41.dat": "0\n"})
    assert ldraw_lib.sticker_backs(lib) == {"stickerback008x041", "stickerback010x033a", "93273b01"}


def test_flat_sticker_on_ldraws_back(tmp_path, with_backs):
    """An 80 x 16 LDU sticker (0.8 x 4.0) takes stickerback008x041 (LDraw's 81.1 x 16), not the
    odd-shaped 008x041a; its print fills the back's top, its sides and underside are the back."""
    with_backs({"stickerback008x041.dat": _flat_back_text("0.8 x  4.1", _rounded(81.108, 16)),
                "stickerback008x041a.dat": _flat_back_text("0.8 x  4.1", [(-40.5, -8), (40.5, -8), (20, 8), (-20, 8)])})
    folder = _sheet(tmp_path, half=(1.6, 0.32))
    path = str(folder / "107614_2.png")
    info = stickers.find(path)
    w, h = Image.open(path).size
    s = stickers.surface(info, w, h)
    assert s.base_lines == ["0 // Sticker back", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\stickerback008x041.dat"]
    assert s.extra["back"].startswith("s\\stickerback008x041.dat")
    # the top's outline is the back's, mapped onto y = -0.25
    top = s.cells[0].map(s.cells[0].poly)
    assert np.allclose(top[:, 1], -0.25)
    back = stickers._flat_outline("stickerback008x041", stickers._backs()[0])
    assert Polygon(top[:, [0, 2]]).symmetric_difference(back).area < 1e-6
    res = convert(path, Options(colors=2), s)
    text, _ = stickers.part_text(res.faces, res.surface, info)
    assert "s\\stickerback008x041.dat" in text and "Sticker body" not in text
    pts = np.concatenate(_polys(text.split("0 // Print\n")[1]))
    assert np.allclose([pts[:, 0].min(), pts[:, 0].max(), pts[:, 2].min(), pts[:, 2].max()],
                       [-40.554, 40.554, -8, 8], atol=0.01)
    # off: the body of our own
    assert stickers.surface(info, w, h, backs=False).base_lines[0] == "0 // Sticker body"


def test_portrait_sticker_turns_the_back(tmp_path, with_backs):
    with_backs({"stickerback008x041.dat": _flat_back_text("0.8 x  4.1", _rounded(81.108, 16))})
    folder = _sheet(tmp_path, half=(0.32, 1.6))  # 16 wide, 80 deep
    info = stickers.find(str(folder / "107614_2.png"))
    s = stickers.surface(info, 512, 160)
    t = s.base_lines[1].split()
    assert t[-1] == "s\\stickerback008x041.dat"
    A = np.array(t[5:14], float).reshape(3, 3)
    assert np.allclose(np.abs(A), [[0, 0, 1], [0, 1, 0], [1, 0, 0]])  # 90 degrees about Y
    top = s.cells[0].map(s.cells[0].poly)
    assert np.allclose([top[:, 0].min(), top[:, 0].max(), top[:, 2].min(), top[:, 2].max()],
                       [-8, 8, -40.554, 40.554], atol=1e-3)


def test_no_back_of_the_shape_keeps_the_body(tmp_path, with_backs):
    with_backs({"stickerback010x038a.dat": _flat_back_text("1.0 x  3.8", [(-38, -10), (38, -10), (20, 10), (-20, 10)])})
    info = stickers.find(str(_sheet(tmp_path) / "107614_2.png"))  # 75 x 20
    s = stickers.surface(info, 512, 160)
    assert s.base_lines[0] == "0 // Sticker body"
    assert "stickerback010x038a.dat is the nearest" in s.extra["back"]
    info.sticker["mesh"]["v"] = (np.array(info.sticker["mesh"]["v"]) * [2, 1, 1]).tolist()  # 150 x 20: no size
    assert "no stickerback010x075.dat" in stickers.surface(info, 512, 160).extra["back"]


def test_formed_sticker_on_ldraws_back(tmp_path, with_backs):
    """LEGO's folded sticker on a 3001; the part's back is in its file turned 90 degrees about Y."""
    R = stickers._turn_y(90)
    with_backs({"3001b01.dat": _fold_back_text(R)})
    folder = _sheet(tmp_path)
    path = str(folder / "107614_2.png")
    info = stickers.find(path)
    w, h = Image.open(path).size
    p = _placement(flat=False, mesh=_folded())
    s = stickers.formed_surface(info, p, FIT0, w, h)
    assert s.extra["back"].startswith("s\\3001b01.dat")
    t = s.base_lines[1].split()
    assert s.base_lines[0] == "0 // Sticker back" and t[-1] == "s\\3001b01.dat"
    assert np.allclose(np.array(t[2:5], float), 0)
    A = np.array(t[5:14], float).reshape(3, 3)  # an LDraw reader puts p at p @ A.T
    assert np.allclose(A.T, R)  # the file's turn undone: its points @ R are the part's again
    # the top: 0.25 out from the back's underside (y = -0.25 on the flat, x = 12.5 down the fold)
    corners = np.vstack([c.map(c.poly) for c in s.cells])
    assert not np.isnan(corners).any()
    flat = corners[:, 0] < 12.4
    assert np.allclose(corners[flat, 1], -0.25, atol=1e-6) and np.allclose(corners[~flat, 0], 12.5, atol=1e-6)
    assert np.allclose([corners[:, 0].min(), corners[:, 1].max(), np.abs(corners[:, 2]).max()], [-37.5, 25, 10])
    # the print covers it all, crack-free
    res = convert(path, Options(colors=2), s)
    from shapely.ops import unary_union
    dom = unary_union([Polygon(c.poly).buffer(0) for c in res.surface.cells])
    chk = mesh_check(res.faces, res.work_w, res.work_h, domain=dom)
    assert chk["open_edges"] == 0 and chk["overused_edges"] == 0 and abs(chk["area_ratio"] - 1) < 1e-6
    text, _ = stickers.formed_text(res.faces, res.surface, info, "3001", name="6480908bc01.dat")
    assert "s\\3001b01.dat" in text and "Sticker body" not in text
    # off: LEGO's mesh with a body of our own
    assert stickers.formed_surface(info, p, FIT0, w, h, backs=False).base_lines[0] == "0 // Sticker body"


def test_formed_back_that_does_not_fit_falls_back(tmp_path, with_backs):
    with_backs({"3001b01.dat": _fold_back_text(np.eye(3), flat_to=-12.75, drop=50)})  # folds 25 LDU sooner
    info = stickers.find(str(_sheet(tmp_path) / "107614_2.png"))
    s = stickers.formed_surface(info, _placement(flat=False, mesh=_folded()), FIT0, 512, 160)
    assert s.base_lines[0] == "0 // Sticker body"
    assert s.extra["back"].startswith("no LDraw back: 3001b01.dat fits")
    s = stickers.formed_surface(info, _placement(host="3005", flat=False, mesh=_folded()),
                                stickers.HostFit("3005", "3005", np.eye(3), np.zeros(3), 0.0, ""), 512, 160)
    assert s.extra["back"] == "no LDraw back: no back for 3005"


def _fold_under(up=0.0, tilt=0.0):
    """The underside of _fold_back_text's back as triangles, up LDU higher, its far end tilt LDU lower."""
    quads = np.array([[(-37.5, 0, -10), (12.25, 0, -10), (12.25, 0, 10), (-37.5, 0, 10)],
                      [(12.25, 0, -10), (12.25, 25, -10), (12.25, 25, 10), (12.25, 0, 10)]], float)
    quads[..., 1] += -up + tilt * (12.25 - quads[..., 0]) / 49.75
    return np.array([q[k] for q in quads for k in ([0, 1, 2], [0, 2, 3])])


def test_a_back_that_lies_on_the_part_is_not_moved_off_it(with_backs, monkeypatch):
    """LEGO's 15068 is not LDraw's: its sticker is a good LDU off the back made for the part (#84)."""
    with_backs({"3001b01.dat": _fold_back_text(np.eye(3))})
    monkeypatch.setattr(stickers, "_host_tris", lambda part, lib: _fold_under())
    name, R, t, res, _, _ = stickers.formed_back("3001", _fold_under(up=1.2))
    assert name == "3001b01" and np.allclose(R, np.eye(3)) and not t.any()
    assert stickers.BACK_FIT < res < stickers.BACK_OWN


def test_a_back_moved_to_where_it_sinks_into_the_part_is_not_used(with_backs, monkeypatch):
    with_backs({"3001b01.dat": _fold_back_text(np.eye(3))})
    monkeypatch.setattr(stickers, "_host_tris", lambda part, lib: _fold_under(up=3, tilt=1))
    assert "does not lie on 3001.dat" in stickers.formed_back("3001", _fold_under(up=3))
    # the same place on a part it does lie on there
    monkeypatch.setattr(stickers, "_host_tris", lambda part, lib: _fold_under(up=3))
    assert np.allclose(stickers.formed_back("3001", _fold_under(up=3))[2], [0, -3, 0], atol=0.01)


def test_repair_faces_drops_slivers_and_cuts_bad_quads():
    from tex2ldraw.ldraw_out import repair_faces
    lines = ["3 0 0 0 0 5 0 0.001 10 0 0",        # no area: its middle corner lies on the long edge
             "3 0 0 0 0 5 0 0.001 5 0 5",         # a neighbour on that corner: moved with it
             "4 0 0 0 0 10 0 0 10 0 10 5 0 2",    # an inward corner
             "4 0 0 0 0 10 0 0 10 3 10 0 0 10",   # twisted
             "4 0 0 0 0 10 0 0 10 0 10 0 0 10",   # fine
             "2 24 0 0 0 1 0 0"]
    out, = repair_faces([lines], digits=3)
    assert out[0] == "3 0 0 0 0 5 0 0 5 0 5"
    assert out[-2:] == lines[-2:]
    assert [ln.split()[0] for ln in out] == ["3", "3", "3", "3", "3", "4", "2"]
    for ln in out[1:5]:  # two triangles per bad quad, each with an area
        P = np.array(ln.split()[2:], float).reshape(3, 3)
        assert np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])) > 1


def test_a_parts_nearly_flat_facets_are_one_stretch_for_a_sticker():
    """Facets in one plane (apart on the part too) and one a hair off it are one flat stretch;
    a facet across a real fold is another."""
    def quad(x, tilt):
        t = np.radians(tilt)
        d = np.array([np.cos(t), -np.sin(t), 0.0]) * 10
        a = np.array([x, 0.0, 0.0])
        return [[a, a + d, a + [0, 0, 10]]]
    tris = np.array(quad(0, 0) + quad(40, 0) + quad(-10, -0.3) + quad(10, 20), float)
    of, N, D = stickers._planes(tris)
    assert of[0] == of[1] == of[2] != of[3]
    assert len(N) == 2


def test_a_sticker_is_read_from_its_sheet_when_another_image_has_its_name(tmp_path):
    """Releases #52: the sticker's picture imported for a custom part hid the sticker itself."""
    from tex2ldraw.ui.server import App
    sheet, mine, lib = tmp_path / "sheet", tmp_path / "images", tmp_path / "textures"
    for d in (sheet, mine, lib):
        d.mkdir()
    for d, names in ((sheet, ["116511_2.png"]), (mine, ["116511_2.png", "own.png"]), (lib, ["own.png", "notes.txt"])):
        for n in names:
            (d / n).write_bytes(b"")
    got = App._texture_folders({"116511_2.png": str(sheet)}, [str(mine), None, str(tmp_path / "gone"), str(lib)])
    assert got == {"116511_2.png": str(sheet), "own.png": str(lib)}


def test_a_project_fetches_its_missing_textures_again(tmp_path, monkeypatch):
    # a print by its decoration, a sticker by its set's sheet (once for the sheet), the folders read again
    from tex2ldraw.ui.server import App
    p = project.Project.open(str(tmp_path / "proj"), create=True)
    p.add_textures(["1042609_0_VME_11218777_3DP_Paint_1.png"])
    for n in (1, 2):
        p.add_textures([f"111531_{n}.png"], {"element": "6528983", "name": f"Sticker {n}", "design": "sticker-6528983"})
    for it in p.items:
        it["source"] = "10352"
    on_disk: set = set()
    calls = []
    app = App.__new__(App)
    app.project, app._dirs = p, {}
    app.reload = lambda: setattr(app, "_dirs", {f: "x" for f in on_disk})
    app._project_view = lambda p: {}
    monkeypatch.setattr(builder_app, "import_decoration",
                        lambda deco, overwrite=False: (calls.append(deco), on_disk.add(f"{deco}_0_VME_11218777_3DP_Paint_1.png")))
    sheet = builder_app.StickerSheet("1", "1", "6528983")
    monkeypatch.setattr(builder_app, "set_stickers", lambda sku: [sheet] if sku == "10352" else [])
    def fetch_sheet(sku, sh, overwrite=False, hosts=True):
        calls.append(sh.element); on_disk.update({"111531_1.png", "111531_2.png"})
        return {"textures": ["111531_1.png", "111531_2.png"], "errors": []}
    monkeypatch.setattr(builder_app, "import_sticker_sheet", fetch_sheet)
    r = app.api_project_refetch({})
    assert (r["fetched"], r["missing"], r["errors"]) == (3, 0, [])
    assert calls == ["1042609", "6528983"]
    # found on disk already: nothing fetched
    calls.clear()
    assert app.api_project_refetch({})["fetched"] == 0 and calls == []


# -- a sticker of your own image (stickers.OwnSticker) ---------------------------------------
def _own_print(path):
    """200 x 120 px: a red disc (x 20 - 100) and a blue bar (to x 180) on clear."""
    im = Image.new("RGBA", (200, 120), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((20, 20, 100, 100), fill=(200, 0, 0, 255))
    d.rectangle((110, 40, 180, 80), fill=(0, 60, 200, 255))
    im.save(path)
    return str(path)


def _own_cut(path):
    """220 x 160 px on white: a magenta cut line 4 px wide round a yellow star."""
    im = Image.new("RGBA", (220, 160), (255, 255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((10, 10, 209, 149), 30, outline=(255, 0, 255, 255), width=4)
    d.polygon([(110, 30), (140, 120), (60, 70), (160, 70), (80, 120)], fill=(240, 200, 0, 255))
    im.save(path)
    return str(path)


def test_own_sticker_is_the_print_and_a_margin_round_it(tmp_path):
    path = _own_print(tmp_path / "mine.png")
    o = stickers.OwnSticker(outline="print", margin=2.0, dpi=300)
    s, image = stickers.own_surface(path, o)
    per_px = 25.4 / 300 / 0.4
    x, z = s.extra["size"]
    # the print spans 161 x 81 px; 2 LDU more on every side
    assert x == pytest.approx(161 * per_px + 4, abs=0.3) and z == pytest.approx(81 * per_px + 4, abs=0.3)
    assert image == path and s.extra["title"] == f"Sticker {z / 20:4.1f} x {x / 20:4.1f} with Pattern"
    res = convert(path, Options(), s)
    text, n = stickers.own_part_text(res.faces, res.surface, name="mine.dat")
    ys = {round(float(v), 3) for line in text.splitlines() if line[:2] in ("3 ", "4 ") for v in line.split()[3::3]}
    assert ys == {-0.25, 0.0} and n > 0
    assert {4, 16} <= set(res.codes_used)  # red, and the margin in part colour


def test_own_sticker_cut_along_the_middle_of_a_cut_line_that_is_not_printed(tmp_path):
    path = _own_cut(tmp_path / "cut.png")
    o = stickers.OwnSticker(outline="color", color="#FF00FF", thickness=0.5, width=110.0)  # 0.5 LDU a px
    s, image = stickers.own_surface(path, o)
    x, z = s.extra["size"]
    assert x == pytest.approx((200 - 4) * 0.5, abs=1.0) and z == pytest.approx((140 - 4) * 0.5, abs=1.0)
    clear = np.array(Image.open(image))
    assert image != path and clear[11, 110, 3] == 0 and clear[80, 110, 3] == 255  # the line is clear, the rest kept
    assert "0.5 LDU thick" in s.mapping and "cut line" in s.mapping
    res = convert(image, Options(), s)
    text, _ = stickers.own_part_text(res.faces, res.surface, name="cut.dat")
    ys = {round(float(v), 3) for line in text.splitlines() if line[:2] in ("3 ", "4 ") for v in line.split()[3::3]}
    assert ys == {-0.5, 0.0}
    assert 14 in res.codes_used and 26 not in res.codes_used  # the yellow star, no magenta line


def test_own_sticker_says_when_the_cut_colour_is_not_there(tmp_path):
    path = _own_print(tmp_path / "mine.png")
    with pytest.raises(ValueError, match="No pixels of the cut colour"):
        stickers.own_surface(path, stickers.OwnSticker(outline="color", color="#00ff00", tolerance=10))
    o = stickers.OwnSticker.from_dict({"outline": "color", "thickness": 0.4, "margin": "x", "dpi": 0})
    assert o.thickness == 0.5 and o.margin == 1.0 and o.dpi == 1.0
