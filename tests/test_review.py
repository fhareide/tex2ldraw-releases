"""Review mode, offline: the tracker's patterned parts, finding LEGO's own part, reading the
tracker's file, the fit, the colours of each side and the two checks."""
import numpy as np
import pytest
from PIL import Image

from tex2ldraw import builder_app, config, geomdump, lego, library, ldraw_lib, review
from tex2ldraw.builder_app import Element, IndexedElement, PartRef
from tex2ldraw.colors import LDColor

LDCONFIG = "0 !COLOUR Black CODE 0 VALUE #1B2A34 EDGE #808080\n0 !COLOUR Red CODE 4 VALUE #B40000 EDGE #333333\n"
HEAD = ("0 Minifig Head with Smile Pattern\n0 Name: 3626cp01.dat\n0 Author: Some One [someone]\n"
        "0 !LDRAW_ORG Unofficial_Part\n0 !LICENSE Licensed under CC BY 4.0 : see CAreadme.txt\n\n"
        "0 BFC CERTIFY CCW\n\n0 !KEYWORDS Rebrickable 3626cpr0001, Bricklink 3626cpb0001\n0 !KEYWORDS Set 60001, Set 60002-1, smile\n"
        "0 !HISTORY 2026-01-01 [someone] First version\n\n"
        "1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\3626cs01.dat\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 4-4disc.dat\n4 4 0 0 0 1 0 0 1 0 1 0 0 1\n")
OFFICIAL = {
    "LDConfig.ldr": LDCONFIG,
    "parts/3626c.dat": "0 Minifig Head\n3 16 0 0 0 1 0 0 0 0 1\n",
    "p/4-4disc.dat": "0 Disc 1.0\n4 16 0 0 0 1 0 0 1 0 1 0 0 1\n",
}
UNOFFICIAL = {
    "parts/3626cp01.dat": HEAD,
    "parts/s/3626cs01.dat": "0 ~Minifig Head - Half\n3 16 0 0 0 2 0 0 0 0 2\n",
    "parts/973p01c01.dat": "0 Minifig Torso with Arms and Stripes Pattern\n0 !LDRAW_ORG Unofficial_Shortcut\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 973p01.dat\n",
    "parts/3001.dat": "0 Brick  2 x  4\n3 16 0 0 0 9 0 0 0 0 9\n",
    "parts/3626cp02.dat": "0 ~Moved to 3626cp01\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 3626cp01.dat\n",
    "parts/4000d01.dat": "0 Sticker  1 x  2 with Stripes Pattern\n4 4 0 0 0 1 0 0 1 0 1 0 0 1\n",
}
COLORS = {0: LDColor(0, "Black", (27, 42, 52), ""), 4: LDColor(4, "Red", (180, 0, 0), ""),
          15: LDColor(15, "White", (255, 255, 255), "")}


def make_dir(path, files):
    for name, text in files.items():
        p = path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return str(path)


@pytest.fixture
def tracker(tmp_path, monkeypatch):
    """A library with unofficial parts, settings of its own, and no network."""
    monkeypatch.setenv("TEX2LDRAW_CONFIG", str(tmp_path / "cfg" / "settings.json"))
    monkeypatch.setattr(config, "_cache", None)
    monkeypatch.setattr(library, "RECHECK", 0.0)
    library.reset()
    ldraw_lib._local.cache_clear()
    config.save({"ldraw_dir": make_dir(tmp_path / "LDraw", OFFICIAL),
                 "unofficial_dir": make_dir(tmp_path / "unofficial", UNOFFICIAL)})
    review._rows.clear()
    monkeypatch.setattr(builder_app, "part_names", lambda: {"3626cpr0001": "Minifig Head with Smile Print"})
    monkeypatch.setattr(builder_app, "_elements_by_part", lambda stamp: {"3626cpr0001": ("6000001", "6000002")})
    el = Element("6000002", "3626", "C", "1000001", "A",
                 [PartRef("3626", "C", "24", [("1000001_0_VME_11003626_2DP_Front_1", "A", "VME_11003626_2DP_Front_1")])])
    monkeypatch.setattr(builder_app, "indexed_elements", lambda: {"6000002": IndexedElement(el, {"60001": 2})})
    yield tmp_path
    library.reset()
    ldraw_lib._local.cache_clear()
    review._rows.clear()


def test_header_gives_the_numbers_its_keywords_name():
    tp = review.read_header(HEAD)
    assert (tp.name, tp.kind, tp.author) == ("3626cp01", "part", "Some One [someone]")
    assert (tp.rebrickable, tp.bricklink, tp.sets) == ("3626cpr0001", "3626cpb0001", ("60001", "60002"))
    assert tp.history == ("2026-01-01 [someone] First version",) and not tp.assembly


def test_only_patterned_unofficial_parts_are_listed(tracker):
    parts = review.tracker_parts()
    assert list(parts) == ["3626cp01", "973p01c01"]  # no plain part, moved stub or sticker; nothing official
    assert parts["973p01c01"].assembly
    rows = {r["name"]: r for r in review.list_rows()}
    assert rows["3626cp01"]["original"] == "found" and rows["973p01c01"]["original"] == ""


def test_original_is_found_through_the_rebrickable_keyword(tracker):
    o = review.find_original(review.tracker_parts()["3626cp01"])
    assert o.found and (o.part, o.element, o.decoration) == ("3626cpr0001", "6000002", "1000001")
    assert [m.design for m in o.moulds] == ["3626"] and "Rebrickable 3626cpr0001" in o.how
    # a part naming no Rebrickable part says so, and what a key would add
    bare = review.read_header("0 Tile with Dots Pattern\n0 !KEYWORDS Bricklink 3070pb999\n", "3070bp99")
    none = review.find_original(bare)
    assert not none.found and "BrickLink number 3070pb999" in none.reason


def test_original_named_by_hand_wins_and_is_checked(tracker):
    tp = review.tracker_parts()["3626cp01"]
    with pytest.raises(ValueError):
        review.set_original("3626cp01", element="12345")  # in no indexed set
    with pytest.raises(ValueError):
        review.set_original("3626cp01", design="3626")  # a design alone
    review.set_original("3626cp01", design="3626;D", decoration="2000002")
    o = review.find_original(tp)
    assert (o.how, o.decoration, o.moulds[0].design, o.moulds[0].revision) == ("picked by hand", "2000002", "3626", "D")
    assert {r["name"]: r["original"] for r in review.list_rows()}["3626cp01"] == "hand"
    review.set_original("3626cp01")
    assert review.find_original(tp).decoration == "1000001"


def test_fresh_files_ask_the_tracker_only_for_unofficial_files(tracker):
    asked = []
    served = {"parts/3626cp01.dat": HEAD.replace("4 4 0 0 0", "4 0 0 0 0"),
              "parts/s/3626cs01.dat": UNOFFICIAL["parts/s/3626cs01.dat"]}

    def get(url):
        rel = url.split("/library/unofficial/")[1]
        asked.append(rel)
        return served[rel].encode() if rel in served else b"<!DOCTYPE html>"
    text, root = review.fresh_files("3626cp01", get)
    assert asked == ["parts/3626cp01.dat", "parts/s/3626cs01.dat"]  # the official primitive is never asked for
    assert "4 0 0 0 0" in text
    assert review.changed_files(root) == ["parts/3626cp01.dat"]
    # the fetched files come before the library's when the part is flattened
    flat = ldraw_lib.flatten_text(text, extra_dirs=(root,))
    assert len(flat.tris) == 5 and 0 in flat.tri_colors
    # read again within a quarter of an hour: nothing is asked
    review.fresh_files("3626cp01", get)
    assert len(asked) == 2
    with pytest.raises(FileNotFoundError):
        review.fresh_files("nosuchp01", get)
    # the copy of the last minutes is used, unless the part is asked for again
    n = len(asked)
    review.fresh_files("3626cp01", get)
    assert len(asked) == n
    review.fresh_files("3626cp01", get, again=True)
    assert len(asked) > n


def test_triangles_know_when_they_come_from_a_primitive(tracker):
    flat = ldraw_lib.flatten_text(HEAD)
    assert flat.tri_prim.tolist() == [False, True, True, False, False]


def quad(x0, x1, y0=0.0, y1=4.0, z=0.0):
    a, b, c, d = [x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]
    return [[a, b, c], [a, c, d]]


def test_overlaps_deeper_than_the_tolerance_only():
    tris = lambda *q: np.array([t for x in q for t in x], float)  # noqa: E731
    assert review.overlaps(tris(quad(0, 4), quad(4, 8))) == []            # meeting on an edge
    assert review.overlaps(tris(quad(0, 4), quad(3.97, 8))) == []         # 0.03 into each other: under 0.05
    found = review.overlaps(tris(quad(0, 4), quad(3, 8)))
    assert len(found) == 1 and found[0]["depth"] == pytest.approx(1.0) and found[0]["area"] == pytest.approx(4.0)
    assert found[0]["at"] == pytest.approx([3.5, 2.0, 0.0], abs=0.4)
    assert review.overlaps(tris(quad(0, 4), quad(3, 8)), tol=1.5) == []
    assert review.overlaps(tris(quad(0, 4), quad(3, 8, z=0.5))) == []     # the wall behind: not on each other
    both = np.ones(4, bool)
    assert review.overlaps(tris(quad(0, 4), quad(3, 8)), prim=both) == []  # two primitives: the library's business
    # facing opposite ways (a sheet's front and back): not an overlap when the winding is known
    back = tris(quad(0, 4), quad(0, 4))
    back[2:] = back[2:, ::-1]
    assert review.overlaps(back, winding=np.ones(4, int)) == []
    assert len(review.overlaps(tris(quad(0, 4), quad(0, 4)), winding=np.ones(4, int))) == 1


def test_gaps_between_faces_that_should_meet():
    tris = lambda *q: np.array([t for x in q for t in x], float)  # noqa: E731
    assert review.gaps(tris(quad(0, 4), quad(4, 8))) == []                # they meet
    assert review.gaps(tris(quad(0, 4), quad(4.03, 8))) == []             # a slit of 0.03: under 0.05
    found = review.gaps(tris(quad(0, 4), quad(4.2, 8)))
    assert len(found) == 1 and found[0]["width"] == pytest.approx(0.2) and found[0]["at"][0] == pytest.approx(4.1)
    assert review.gaps(tris(quad(0, 4), quad(6, 8))) == []                # 2 LDU apart: an opening, not a slit
    # a corner on another face's edge (a T-junction) is not a gap
    assert review.gaps(tris(quad(0, 4), quad(4, 8, 0, 2), quad(4, 8, 2, 4))) == []
    # the slit's rims carry edge lines: meant to be open
    rims = np.array([[[4, 0, 0], [4, 4, 0]], [[4.2, 0, 0], [4.2, 4, 0]]], float)
    assert review.gaps(tris(quad(0, 4), quad(4.2, 8)), lines=rims) == []
    # something covers the strip (the faces overlap instead): no gap
    assert review.gaps(tris(quad(0, 4.2), quad(4, 8))) == []
    # a wedge: the faces share a corner and open up to 0.3
    wedge = np.array([[[0, 0, 0], [4, 0, 0], [4, 4, 0]], [[0, 0, 0], [3.7, 4, 0], [0, 4, 0]]], float)
    assert [g["width"] > 0.1 for g in review.gaps(wedge)] == [True]


def test_face_check_reads_a_flattened_part(tracker):
    text = "0 Tile with Dots Pattern\n4 16 0 0 0 4 0 0 4 0 4 0 0 4\n4 4 3 0 0 8 0 0 8 0 4 3 0 4\n4 4 0 0 4.2 4 0 4.2 4 0 8 0 0 8\n"
    r = review.face_check(ldraw_lib.flatten_text(text))
    assert (len(r["overlaps"]), len(r["gaps"]), r["faces"]) == (1, 1, 6)
    assert review.face_check(ldraw_lib.flatten_text(text), 0.25)["gaps"] == []


def test_rectify_finds_the_triangles_that_make_quads(tracker):
    sub = ("0 ~Half\n3 4 0 0 0 4 0 0 4 0 4\n3 4 0 0 0 4 0 4 0 0 4\n"   # a square in two halves
           "3 4 10 0 0 14 0 0 14 0 4\n2 24 10 0 0 14 0 4\n3 4 10 0 0 14 0 4 10 0 4\n"  # a line along the diagonal: left
           "3 15 20 0 0 24 0 0 24 0 4\n3 4 20 0 0 24 0 4 20 0 4\n"      # two colours: left
           "3 4 30 0 0 34 0 0 34 0 4\n3 4 30 0 0 34.0 0 4.00 30 1 4\n")  # not in one plane: left
    r = review.rectify_file(sub)
    assert r["triangles"] == 8 and [p["lines"] for p in r["pairs"]] == [[2, 3]]
    assert r["pairs"][0]["quad"].startswith("4 4 ") and len(r["text"].splitlines()) == len(sub.splitlines()) - 1
    assert review.rectify_file("0 x\n3 4 0 0 0 4.0 0 0 4 0 4\n3 4 0 0 0 4 0 4.000 0 0 4\n")["pairs"]  # 4.0 is 4
    main = "0 Part\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\3626cs01.dat\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 4-4disc.dat\n"
    assert review.rectify_check("3626cp01.dat", main) == {"files": [], "pairs": 0, "checked": 2}  # the primitive is not read
    got = review.rectify_check("3626cp01.dat", main, (make_dir(tracker / "fresh", {"parts/s/3626cs01.dat": sub}),))
    assert got["pairs"] == 1 and got["files"][0]["file"] == "s\\3626cs01.dat"


def _texture(path, split=32, size=64, blob=None):
    """A print 64 px wide for a 16 LDU face (4 px an LDU): red left of `split`, clear right of it."""
    px = np.zeros((size, size, 4), np.uint8)
    px[:, :split] = (180, 0, 0, 255)
    if blob:
        x, y, r = blob
        px[y - r:y + r, x - r:x + r] = (27, 42, 52, 255)
    Image.fromarray(px, "RGBA").save(path)
    return str(path)


def _face(split=8.0):
    """LEGO's surface (a 16 x 16 LDU square with the texture over all of it) and a tracker part
    of the same square: red (4) left of `split`, the part's colour right of it."""
    tris = np.array([[[0, 0, 0], [16, 0, 0], [16, 16, 0]], [[0, 0, 0], [16, 16, 0], [0, 16, 0]]], float)
    uvs = np.array([[[0, 1], [1, 1], [1, 0]], [[0, 1], [1, 0], [0, 0]]], float)  # v up: y = 0 is the top row
    text = (f"4 4 0 0 0 {split} 0 0 {split} 16 0 0 16 0\n4 16 {split} 0 0 16 0 0 16 16 0 {split} 16 0\n")
    return tris, uvs, ldraw_lib.flatten_text(text)


def test_print_diff_leaves_small_shifts_alone(tmp_path):
    tris, uvs, flat = _face(8.0)
    same = review.print_diff(_texture(tmp_path / "a.png", 32), uvs, tris, flat, COLORS, tol=0.5, size=64)
    assert same["area"] == 0 and same["px_per_ldu"] == pytest.approx(4.0) and same["compared"] == pytest.approx(256, rel=0.02)
    # LEGO's red reaches 1 LDU further: no difference at 2 LDU, a strip of 16 LDU² at a quarter LDU
    shifted = _texture(tmp_path / "b.png", 36)
    assert review.print_diff(shifted, uvs, tris, flat, COLORS, tol=2.0, size=64)["area"] == 0
    strip = review.print_diff(shifted, uvs, tris, flat, COLORS, tol=0.25, size=64)
    assert strip["area"] == pytest.approx(12.0, abs=5.0) and strip["regions"][0]["at"][0] == pytest.approx(8.5, abs=0.5)
    assert strip["png"].startswith("data:image/png;base64,")


def test_print_diff_finds_what_one_side_lacks(tmp_path):
    tris, uvs, flat = _face(8.0)
    # LEGO's print has a black square of 4 x 4 LDU the tracker part has nothing of
    d = review.print_diff(_texture(tmp_path / "c.png", 32, blob=(48, 32, 8)), uvs, tris, flat, COLORS, tol=1.0, size=64)
    assert d["area"] == pytest.approx(16.0, abs=2.0)
    assert d["regions"][0]["at"] == pytest.approx([12.0, 8.0, 0.0], abs=0.3)
    # the tracker part painted in the element's own colour counts as unprinted
    white = ldraw_lib.flatten_text("4 4 0 0 0 8 0 0 8 16 0 0 16 0\n4 15 8 0 0 16 0 0 16 16 0 8 16 0\n")
    assert review.print_diff(_texture(tmp_path / "d.png", 32), uvs, tris, white, COLORS, tol=0.5, base=15, size=64)["area"] == 0
    kept = {}
    review.print_diff(_texture(tmp_path / "e.png", 32), uvs, tris, flat, COLORS, tol=0.5, size=64, kept=kept)
    assert kept["surface"]["T"].shape == (64, 64)  # the slow half is kept for another tolerance


def test_print_diff_finds_a_thin_line_drawn_somewhere_else(tmp_path):
    tris, uvs, _ = _face(8.0)
    # LEGO's print: a red line half an LDU wide at x = 4; the tracker part has it at x = 11
    px = np.zeros((64, 64, 4), np.uint8)
    px[:, 15:17] = (180, 0, 0, 255)
    tex = str(tmp_path / "g.png")
    Image.fromarray(px, "RGBA").save(tex)
    def part(x):
        return ldraw_lib.flatten_text(f"4 16 0 0 0 {x} 0 0 {x} 16 0 0 16 0\n4 4 {x} 0 0 {x + .5} 0 0 {x + .5} 16 0 {x} 16 0\n"
                                      f"4 16 {x + .5} 0 0 16 0 0 16 16 0 {x + .5} 16 0\n")
    moved = review.print_diff(tex, uvs, tris, part(10.75), COLORS, tol=2.0, size=64)
    assert moved["area"] == pytest.approx(16.0, abs=4.0)                 # both lines, 8 LDU² each
    assert sorted(round(r["at"][0]) for r in moved["regions"]) == [4, 11]
    assert review.print_diff(tex, uvs, tris, part(10.75), COLORS, tol=2.0, size=64, thin=False)["area"] == 0
    assert review.print_diff(tex, uvs, tris, part(4.75), COLORS, tol=2.0, size=64)["area"] == 0  # a little to the side
    # a speck is no line: left alone
    dot = np.zeros((64, 64, 4), np.uint8)
    dot[30:32, 30:32] = (180, 0, 0, 255)
    Image.fromarray(dot, "RGBA").save(tex)
    plain = ldraw_lib.flatten_text("4 16 0 0 0 16 0 0 16 16 0 0 16 0\n4 4 20 0 0 21 0 0 21 1 0 20 1 0\n")
    assert review.print_diff(tex, uvs, tris, plain, COLORS, tol=2.0, size=64)["area"] == 0


def test_a_region_of_another_colour_is_unprinted_in_its_colour(tmp_path):
    tris, uvs, _ = _face(8.0)
    # the tracker part: red print left, the boot's own tan (19) right, where LEGO's print is clear
    boot = ldraw_lib.flatten_text("4 4 0 0 0 8 0 0 8 16 0 0 16 0\n4 19 8 0 0 16 0 0 16 16 0 8 16 0\n")
    tex = _texture(tmp_path / "f.png", 32)
    assert review.print_diff(tex, uvs, tris, boot, COLORS, tol=0.5, size=64)["area"] > 50
    assert review.print_diff(tex, uvs, tris, boot, COLORS, tol=0.5, size=64, bases=np.array([19, 19]))["area"] == 0


@pytest.mark.lego
def test_materials_of_the_part_with_the_print():
    model = ('<Part designID="3001;C" materials="21:0"/>'
             '<Part designID="1022965;A" materials="21:0,38:0" decoration="0:0,1039019;B:1"/>')
    assert lego.part_materials(model, {"1039019"}) == ["21", "38"]
    assert lego.part_materials(model, {"777"}) == []


def test_a_finding_names_its_lines(tracker, tmp_path):
    sub = tmp_path / "parts" / "s"
    sub.mkdir(parents=True)
    (sub / "zz1s01.dat").write_text("0 half\n0 BFC CERTIFY CCW\n\n4 16 0 0 0 10 0 0 10 0 10 0 0 10\n")
    text = ("0 A part\n0 BFC CERTIFY CCW\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\zz1s01.dat\n"
            "0 // a comment\n4 4 2 0 2 8 0 2 8 0 8 2 0 8\n")
    dirs = (str(tmp_path),)
    flat = ldraw_lib.flatten_text(text, extra_dirs=dirs)
    got = review.face_check(flat, 0.05, text, dirs, "zz1.dat")
    assert len(got["overlaps"]) == 1 and "faces" not in got["overlaps"][0]
    assert got["overlaps"][0]["source"] == [
        {"file": "zz1.dat", "line": 5, "text": "4 4 2 0 2 8 0 2 8 0 8 2 0 8"},
        {"file": "s\\zz1s01.dat", "line": 4, "text": "4 16 0 0 0 10 0 0 10 0 10 0 0 10"}]


def _square(z, uv=((0, 0), (1, 1)), x=(0, 10)):
    (u0, v0), (u1, v1) = uv
    tris = np.array(quad(x[0], x[1], 0, 10, z), float)
    uvs = np.array([[[u0, v0], [u1, v0], [u1, v1]], [[u0, v0], [u1, v1], [u0, v1]]], float)
    return geomdump.FaceMesh(tris, uvs)


def test_a_print_lies_on_the_surface_named_like_it(tmp_path, monkeypatch):
    """LEGO names 2654's print ..._2DP_Top_1 and its surface ..._LEG_Top_1."""
    tex = "1060923_0_VME_11002654_2DP_Top_1.png"
    monkeypatch.setattr(review, "texture_path", lambda t: _texture(tmp_path / "t.png", 32))
    objs = {"Shell": _square(0.0), "VME_11002654_LEG_Top_1": _square(5.0)}
    placing = {}
    assert review.print_objects("2654", [tex], objs, placing=placing) == {"VME_11002654_LEG_Top_1": (tex, False)}
    assert placing[tex]["choice"] == placing[tex]["auto"] == "VME_11002654_LEG_Top_1" and not placing[tex]["hand"]
    assert [o["id"] for o in placing[tex]["options"]] == ["shell", "VME_11002654_LEG_Top_1"]
    # by hand: the whole part instead
    got = review.print_objects("2654", [tex], objs, picked={tex: "shell"}, placing=placing)
    assert got == {"Shell": (tex, False)} and placing[tex]["hand"] and placing[tex]["auto"] == "VME_11002654_LEG_Top_1"


def test_the_tracker_part_says_which_surface_the_print_is_on(tmp_path, monkeypatch):
    """No surface is named like the texture, and the part is printed where another surface lies."""
    tex = "1_0_VME_777_3DP_Paint_1.png"
    monkeypatch.setattr(review, "texture_path", lambda t: _texture(tmp_path / "t.png", 64))
    objs = {"Shell": _square(0.0), "VME_777_LEG_Side_1": _square(0.0, x=(20, 30))}
    flat = ldraw_lib.flatten_text("4 16 0 0 0 10 0 0 10 10 0 0 10 0\n4 4 20 0 0 30 0 0 30 10 0 20 10 0\n")
    placing = {}
    got = review.print_objects("777", [tex], objs, flat, placing=placing)
    assert got == {"VME_777_LEG_Side_1": (tex, False)}
    agree = {o["id"]: o["agree"] for o in placing[tex]["options"]}
    assert agree["VME_777_LEG_Side_1"] > 0.8 and agree["shell"] < 0.1


def test_colours_of_each_side(tmp_path):
    flat = ldraw_lib.flatten_text("4 4 0 0 0 4 0 0 4 0 4 0 0 4\n4 0 4 0 0 6 0 0 6 0 4 4 0 4\n4 16 6 0 0 9 0 0 9 0 4 6 0 4\n")
    assert review.part_colours(flat) == [{"code": 4, "area": 16.0, "share": 0.6667}, {"code": 0, "area": 8.0, "share": 0.3333}]
    got = review.texture_colours([_texture(tmp_path / "t.png", 48, blob=(8, 8, 4))], COLORS)
    assert [c["code"] for c in got] == [4, 0] and got[0]["share"] > 0.9  # the clear pixels are not counted


def test_the_blends_of_an_edge_are_no_colours_of_the_print(tmp_path):
    from PIL import Image, ImageFilter
    im = Image.new("RGB", (96, 96), (255, 255, 255))
    im.paste((0, 0, 0), (0, 0, 96, 48))
    im.filter(ImageFilter.GaussianBlur(1.2)).save(tmp_path / "soft.png")  # greys between the two
    got = review.texture_colours([str(tmp_path / "soft.png")], COLORS)
    assert sorted(c["code"] for c in got) == [0, 15]


def test_colours_in_rebrickables_name(monkeypatch):
    table = {n: {"id": i, "name": n, "rgb": "000000", "is_trans": "False"}
             for i, n in enumerate(["Black", "White", "Blue", "Dark Blue", "Red"])}
    monkeypatch.setattr(review, "_colour_table", lambda: table)
    got = review.named_colours("Pig with Black Eyes, Dark Blue Trim and White Pupils Print", COLORS)
    assert [c["name"] for c in got] == ["Black", "Dark Blue", "White"] and got[0]["code"] == 0


def test_fit_moves_the_mould_onto_the_part():
    rng = np.random.default_rng(1)
    # a lopsided box, so only one way of standing it fits
    box = np.array([t for z in (0.0, 9.0) for t in quad(0, 20, 0, 12, z)]
                   + [[[0, 0, 0], [20, 0, 0], [20, 0, 9]], [[0, 0, 0], [20, 0, 9], [0, 0, 9]]]
                   + [[[0, 0, 0], [0, 12, 0], [0, 12, 9]], [[0, 0, 0], [0, 12, 9], [0, 0, 9]]], float)
    fine, tag = review._split(box, np.arange(len(box)), 2.0)
    assert len(fine) > len(box) and set(tag) == set(range(len(box)))
    assert review._areas(fine).sum() == pytest.approx(review._areas(box).sum())
    moved = fine + rng.normal(0, 0.01, (1, 1, 3)) + [3.0, -2.0, 5.0]
    objs = {"Shell": geomdump.FaceMesh(moved, np.zeros((len(moved), 3, 2)))}
    R, t, res = review.fit(objs, box)
    assert res < 0.2 and np.allclose(R, np.eye(3)) and t == pytest.approx([-3.0, 2.0, -5.0], abs=0.2)


def test_a_brick_hollowed_out_another_way_is_not_pulled_off_its_place(monkeypatch):
    """LEGO's 1 x 3 brick has a thicker top than LDraw's and is the same size (issue #88): lined up by
    where most of its corners lie, it sat 1.25 LDU too low, in Review and in Prints."""
    def box(x, y0, y1, z):
        c = np.array([[a, b, d] for a in (-x, x) for b in (y0, y1) for d in (-z, z)], float)
        return [c[[a, b, d]] for q in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
                for a, b, d in (q[:3], (q[0], q[2], q[3]))]
    top = lambda y: review._split(np.array(box(26, y, y, 6)), np.arange(12), 8.0)[0]  # noqa: E731 - inside it
    ldraw = np.concatenate([np.array(box(30, 0, 24, 10)), top(4.0)])
    inside = top(5.25)
    inside[..., 1] += 0.2 * np.sin(inside[..., 0])  # not all of it equally far off, as on a real part
    lego = np.concatenate([np.array(box(30, 0, 24, 10)), inside]) + [20.0, -24.0, 0.0]
    objs = {"Shell": geomdump.FaceMesh(lego, np.zeros((len(lego), 3, 2)))}
    target, pts, ld = geomdump.FaceMesh(ldraw, np.zeros((len(ldraw), 3, 2))), lego.reshape(-1, 3), ldraw.reshape(-1, 3)
    middle = (ld.min(0) + ld.max(0)) / 2 - (pts.min(0) + pts.max(0)) / 2
    assert abs(geomdump._icp(pts, target, middle, 12)[1] - 24) > 0.5  # what it did
    R, t, _ = review.fit(objs, ldraw)
    assert np.allclose(R, np.eye(3)) and t == pytest.approx([-20.0, 24.0, 0.0], abs=0.01)
    monkeypatch.setattr(geomdump, "_prepared", lambda *a, **k: (objs, pts, target, ld))
    _, R, t, _ = geomdump._fit.__wrapped__("x", "x.dat", "", False, 0.0, False, (0, 0, 0))
    assert np.allclose(R, np.eye(3)) and t == pytest.approx([-20.0, 24.0, 0.0], abs=0.01)


def test_fit_of_a_part_with_more_on_it_than_the_mould(monkeypatch):
    """A torso with its arms and hands on (issue #70): the hands reach forward and down, so the
    middle of the part is not the middle of LEGO's mould, which is the torso alone."""
    def box(x0, x1, y0, y1, z0, z1):
        c = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
        return [c[[a, b, d]] for q in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
                for a, b, d in (q[:3], (q[0], q[2], q[3]))]
    torso = np.array(box(-18, 18, 0, 32, -10, 10) + box(-6, 6, -12, 0, -6, 6))
    arms = np.array(box(-31, -19, 4, 39, -24, 4) + box(19, 31, 4, 39, -24, 4))
    fine, _ = review._split(torso, np.arange(len(torso)), 4.0)
    objs = {"Shell": geomdump.FaceMesh(fine + [10.0, -32.0, 0.0], np.zeros((len(fine), 3, 2)))}
    part = np.concatenate([torso, arms])
    R, t, res = review.fit(objs, part)
    assert np.allclose(R, np.eye(3)) and res < 0.3 and t == pytest.approx([-10.0, 32.0, 0.0], abs=0.3)
    monkeypatch.setattr(review, "_from_the_edges", lambda *a: None)  # from the middle alone it ends up elsewhere
    assert np.abs(review.fit(objs, part)[1] - [-10.0, 32.0, 0.0]).max() > 1


def test_pages_and_pictures_only_from_known_sites(tracker):
    tp = review.tracker_parts()["3626cp01"]
    assert review.page_url(tp, "tracker") == "https://library.ldraw.org/parts/unofficial/parts/3626cp01.dat"
    assert review.page_url(tp, "rebrickable") == "https://rebrickable.com/parts/3626cpr0001/"
    assert review.page_url(tp, "bricklink").endswith("P=3626cpb0001")
    assert review.page_url(tp, "set", set_num="60001") == "https://rebrickable.com/sets/60001-1/"
    assert review.page_url(tp, "set", set_num="ALM6150-1") == "https://rebrickable.com/sets/ALM6150-1/"
    assert review.page_url(tp, "element", set_num="6448237").endswith("pick-a-brick?query=6448237")
    with pytest.raises(ValueError):
        review.page_url(tp, "set", set_num="../x")
    with pytest.raises(ValueError):
        review.page_url(tp, "element", set_num="x&y")
    with pytest.raises(ValueError):
        review.remote_image("https://example.com/x.jpg")
    assert review.facts_api("3626cpr0001") is None  # no key: nothing is asked


def test_thumbnail_is_found_through_the_parts_page(tracker):
    tp = review.tracker_parts()["3626cp01"] if "3626cp01" in review.tracker_parts() else next(iter(review.tracker_parts().values()))
    png, asked = b"\x89PNG small", []

    def get(url):
        asked.append(url)
        if url.endswith(".dat"):
            return f'<img src="https://library.ldraw.org/media/parts/77/{tp.name}.png?v=1">'.encode()
        return png if "/media/parts/77/conversions/" in url else None

    assert review.thumbnail(tp, get) == png and len(asked) == 2
    assert review.thumbnail(tp, get) == png and len(asked) == 2  # kept


def test_header_is_held_against_rebrickable():
    tp = review.TrackerPart("x", "t", "part", rebrickable="3626cpr1", bricklink="3626cpb1", sets=("60001", "70000"))
    free = {"part": "3626cpr1", "name": "Head", "sets": [{"set": "60001", "count": 1}, {"set": "70000", "count": 0, "keyword": True}]}
    got = review.header_check(tp, free)
    assert [h["state"] for h in got] == ["ok", "info", "ok", "info"]  # without a key a set is confirmed, never doubted
    api = {"name": "Head", "bricklink": ["3626cpb9"], "sets": [{"set": "60001-1"}, {"set": "60002-1"}]}
    got = review.header_check(tp, free, api)
    assert [h["state"] for h in got] == ["ok", "warn", "ok", "warn", "info"]
    assert "3626cpb9" in got[1]["text"] and "70000" in got[3]["text"] and "60002" in got[4]["text"]


def test_colours_are_paired_with_rebrickables(monkeypatch):
    rows = [{"id": "4", "name": "Red", "rgb": "B40000", "is_trans": "False"},
            {"id": "1089", "name": "Warm Tan", "rgb": "CCA373", "is_trans": "False"}]
    monkeypatch.setattr(review, "_colour_table", lambda: {r["name"]: r for r in rows})
    cols = {4: LDColor(4, "Red", (180, 0, 0), ""), 371: LDColor(371, "Medium Tan", (204, 163, 115), ""),
            0: LDColor(0, "Black", (27, 42, 52), "")}
    to_rb, to_ld = review.colour_names(cols)
    assert to_rb == {4: "Red", 371: "Warm Tan"} and to_ld == {"Red": 4, "Warm Tan": 371}


def test_free_facts_need_no_key(tracker, monkeypatch):
    monkeypatch.setattr(builder_app, "catalog", lambda: builder_app.Catalog(
        {"60001": {"name": "Fire Car", "year": "2026", "theme": "City"}},
        {"6000001": {"part": "3626cpr0001", "name": "x", "color": "Yellow"}, "6000002": {"part": "3626cpr0001", "name": "x", "color": "Black"}}))
    monkeypatch.setattr(builder_app, "_csv", lambda name, max_age=None: [{"id": "0", "name": "Black", "rgb": "05131D"},
                                                                          {"id": "14", "name": "Yellow", "rgb": "F2CD37"}])
    tp = review.tracker_parts()["3626cp01"]
    f = review.facts(tp, review.find_original(tp), {14: LDColor(14, "Yellow", (250, 200, 10), ""), 0: LDColor(0, "Black", (27, 42, 52), "")})
    assert (f["part"], f["name"], f["bricklink"]) == ("3626cpr0001", "Minifig Head with Smile Print", "3626cpb0001")
    assert [(c["element"], c["name"], c["hex"], c["ldraw"]) for c in f["colours"]] == [
        ("6000001", "Yellow", "#F2CD37", 14), ("6000002", "Black", "#05131D", 0)]
    assert [(s["set"], s["name"], s["count"]) for s in f["sets"]] == [("60001", "Fire Car", 2), ("60002", "", 0)]
    assert not f["connected"]


def test_a_round_part_is_turned_to_where_its_print_agrees(monkeypatch):
    # releases #64: a dish fits the tracker part's shape at any turn about its axis; LEGO's part is
    # turned to where its print falls on the tracker's.
    from types import SimpleNamespace
    from tex2ldraw import geomdump, review
    n = 24
    ring = np.array([[np.cos(2 * np.pi * k / n) * 20, 0, np.sin(2 * np.pi * k / n) * 20] for k in range(n)])
    shell = np.array([[np.zeros(3), ring[k], ring[(k + 1) % n]] for k in range(n)])
    mark = np.array([[[18, -0.1, 0], [19, -0.1, 1], [19, -0.1, -1]]], float)  # the print, at +x
    objs = {"Shell": geomdump.FaceMesh(shell, np.zeros((n, 3, 2))),
            "VME_1_2DP_Top_1": geomdump.FaceMesh(mark, np.zeros((1, 3, 2)))}
    o = SimpleNamespace(prints={"VME_1_2DP_Top_1": ("t.png", False)}, objs=objs, regions={}, turned=0.0)
    monkeypatch.setattr(review, "_print_agreement",  # the tracker has its print at -x
                        lambda o, objs: 0.5 - objs["VME_1_2DP_Top_1"].tris[..., 0].mean() / 40)
    assert review._turn_to_print(o, shell)
    assert o.turned == 180.0 and o.objs["VME_1_2DP_Top_1"].tris[..., 0].mean() < -17
    # already where it agrees: left as it is
    assert not review._turn_to_print(o, shell)


def test_search_takes_a_file_name(tracker):  # #79
    from tex2ldraw.ui.server import App
    names = lambda q: [r["name"] for r in App.api_review_parts({"q": [q]})["items"]]  # noqa: E731
    assert names("3626cp01") == names("3626cp01.dat") == names("3626CP01.DAT") == ["3626cp01"]


def test_the_bare_minifig_category_is_warned_of():  # #81
    def check(title, category=""):
        tp = review.read_header(f"0 {title}\n0 Name: x.dat\n" + (f"0 !CATEGORY {category}\n" if category else ""))
        return review.category_check(tp)
    assert '"Minifig Torso"' in check("Minifig Torso with Stripes Pattern", "Minifig")
    assert '"Minifig Torso"' in check("Minifig Torso with Thick Long Arms with Circles Pattern", "Minifig")
    assert '"Minifig Upper"' in check("Minifig Torso with Arms and Light Nougat Hands with Suit Pattern", "Minifig")
    assert '"Minifig Lower"' in check("Minifig Hips and Legs with Sash Pattern", "Minifig")
    assert '"Minifig Hips"' in check("Minifig Hips with Sash Pattern", "Minifig")
    assert '"Minifig Head"' in check("~Minifig Head with Smile Pattern")  # no line: the title's first word
    assert "looks right" not in check("Minifig Head Wrap with Crown Pattern", "Minifig") != ""
    assert check("Minifig Head with Smile Pattern", "Minifig Head") == ""
    assert check("Tile  1 x  2 with Stripes Pattern") == ""
    tp = review.read_header("0 Minifig Leg Left with Knee Pattern\n0 !CATEGORY Minifig\n")
    assert [h["state"] for h in review.header_check(tp, {})][0] == "warn"


def _dish(monkeypatch, agree):
    from tex2ldraw import geomdump
    n = 24
    ring = np.array([[np.cos(2 * np.pi * k / n) * 20, 0, np.sin(2 * np.pi * k / n) * 20] for k in range(n)])
    shell = np.array([[np.zeros(3), ring[k], ring[(k + 1) % n]] for k in range(n)])
    mark = np.array([[[18, -0.1, 0], [19, -0.1, 1], [19, -0.1, -1]]], float)  # the print, at +x
    objs = {"Shell": geomdump.FaceMesh(shell, np.zeros((n, 3, 2))),
            "VME_1_2DP_Top_1": geomdump.FaceMesh(mark, np.zeros((1, 3, 2)))}
    prints = {"VME_1_2DP_Top_1": ("t.png", False)}
    monkeypatch.setattr(review, "_place_prints", lambda o: setattr(o, "prints", prints))
    monkeypatch.setattr(review, "_print_agreement", lambda o, objs: agree(objs["VME_1_2DP_Top_1"].tris[..., 0].mean() / 19))
    return review.Opened("x", None, "", (), None, {}, None, objs=objs, unturned=objs, target=shell)


def test_a_part_printed_nearly_all_over_is_turned_too(monkeypatch):  # #86: 0.83 as it lay, 0.95 half a turn on
    o = _dish(monkeypatch, lambda x: 0.89 - 0.06 * x)
    review._turn(o)
    assert o.turned == 180.0 and not o.turned_by_hand
    o = _dish(monkeypatch, lambda x: 0.50 - 0.06 * x)  # as small a gain, where neither turn agrees well
    review._turn(o)
    assert o.turned == 0.0


def test_a_turn_by_hand_is_kept(tracker, monkeypatch):  # #86
    x = lambda o: o.objs["VME_1_2DP_Top_1"].tris[..., 0].mean()  # noqa: E731
    o = _dish(monkeypatch, lambda x: 0.5 - x / 2)
    review._turn(o)
    assert o.turned == 180.0 and x(o) < -17
    review.set_turn(o, 90)
    assert o.turned == 270.0 and o.turned_by_hand and abs(x(o)) < 1
    review.set_turn(o, 90)
    assert o.turned == 0.0 and o.turned_by_hand and x(o) > 17  # by hand, though the print agrees better turned
    again = _dish(monkeypatch, lambda x: 0.5 - x / 2)  # opened anew
    review._turn(again)
    assert again.turned == 0.0 and again.turned_by_hand
    review.set_turn(o, None)
    assert o.turned == 180.0 and not o.turned_by_hand and review.turns() == {}
    review.set_turn(o, 90)
    review.set_original("x", design="3626", decoration="1000001")  # another original: the turn was the old one's
    assert review.turns() == {}
