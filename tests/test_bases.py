"""Shared base parts (bases.py): one clean part for every print of a mould LDraw lacks."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from tex2ldraw import autoparts, bases, parts_split
from tex2ldraw.geomdump import FaceMesh
from tex2ldraw.lego_parts import PartSpec


def grid(n=8):
    """A flat n x n grid of quads (two triangles each), its UVs the unit square; triangle 2 * (row * n + col) + k."""
    tris, uvs = [], []
    for r in range(n):
        for c in range(n):
            p = [np.array([c, 0, r], float), np.array([c + 1, 0, r], float),
                 np.array([c + 1, 0, r + 1], float), np.array([c, 0, r + 1], float)]
            q = [np.array([c / n, 1 - r / n]), np.array([(c + 1) / n, 1 - r / n]),
                 np.array([(c + 1) / n, 1 - (r + 1) / n]), np.array([c / n, 1 - (r + 1) / n])]
            for a, b, d in ((0, 1, 2), (0, 2, 3)):
                tris.append([p[a], p[b], p[d]]); uvs.append([q[a], q[b], q[d]])
    return {"Shell": FaceMesh(np.array(tris), np.array(uvs))}


def png(path, boxes, size=80):
    """An 80 px print, opaque in each (x0, y0, x1, y1) box of texture px (one grid cell is 10 px)."""
    a = np.zeros((size, size, 4), np.uint8)
    for x0, y0, x1, y1 in boxes:
        a[y0:y1, x0:x1] = 255
    Image.fromarray(a).save(path)
    return str(path)


def cells_of(patch, n=8):
    """{(row, col)} of the grid cells a patch array covers (both triangles)."""
    return {(i // 2 // n, i // 2 % n) for i, p in enumerate(patch) if p >= 0}


def test_patches_are_what_the_prints_paint(tmp_path):
    objs = grid()
    a = png(tmp_path / "a.png", [(12, 12, 28, 28)])       # cells (1..2, 1..2)
    b = png(tmp_path / "b.png", [(52, 52, 58, 58), (75, 5, 76, 6)])  # cell (5, 5), and a 1 px speck in (0, 7)
    prints = [{"texture": "a", "path": a, "place": None}, {"texture": "b", "path": b, "place": None}]
    d = bases.compute(objs, ["Shell"], prints, speck_px=20)
    assert len(d["patches"]) == 2
    first = [i for i, p in enumerate(d["patch"]["Shell"]) if p == 0]
    assert cells_of([0 if i in first else -1 for i in range(128)]) == {(r, c) for r in range(1, 3) for c in range(1, 3)}
    assert d["patches"][0]["prints"] == ["a"] and d["patches"][1]["prints"] == ["b"]
    assert (0, 7) not in cells_of(d["patch"]["Shell"])  # the speck is left out ...
    assert d["prints"][1]["outside"] > 0 and d["prints"][0]["outside"] == 0  # ... and counted off the base
    # a print left out still shows what it paints, but no longer shapes the base
    d2 = bases.compute(objs, ["Shell"], [prints[0], {**prints[1], "used": False}], speck_px=20)
    assert len(d2["patches"]) == 1 and d2["prints"][1]["tris"]["Shell"]


def test_placement_moves_the_base(tmp_path):
    objs = grid()
    a = png(tmp_path / "a.png", [(12, 12, 18, 18)])  # cell (1, 1)
    still = bases.compute(objs, ["Shell"], [{"texture": "a", "path": a, "place": None}])
    moved = bases.compute(objs, ["Shell"], [{"texture": "a", "path": a, "place": [50, 0, 100, 100]}])  # 40 px right
    assert cells_of(still["patch"]["Shell"]) == {(1, 1)}
    assert cells_of(moved["patch"]["Shell"]) == {(1, 5)}


def test_holes_filled_and_edits(tmp_path):
    objs = grid()
    ring = png(tmp_path / "r.png", [(10, 10, 40, 13), (10, 37, 40, 40), (10, 10, 13, 40), (37, 10, 40, 40)])
    d = bases.compute(objs, ["Shell"], [{"texture": "r", "path": ring, "place": None}])
    assert (2, 2) in cells_of(d["patch"]["Shell"])  # inside the ring: filled
    keep_out = list(range(2 * (2 * 8 + 2), 2 * (2 * 8 + 2) + 2))
    d = bases.compute(objs, ["Shell"], [{"texture": "r", "path": ring, "place": None}],
                      edits={"Shell": {"remove": keep_out, "add": [0, 1]}})
    assert (2, 2) not in cells_of(d["patch"]["Shell"]) and (0, 0) in cells_of(d["patch"]["Shell"])


def test_fit_and_files_follow_the_patches(tmp_path):
    objs = grid()
    a = png(tmp_path / "a.png", [(12, 12, 28, 28), (52, 52, 58, 58)])
    d = bases.compute(objs, ["Shell"], [{"texture": "a", "path": a, "place": None}])
    spec = PartSpec("1199999", "auto1199999", "99999", "Thing", (("Paint", "Shell"),), dump="99999")
    plain = autoparts.fit_original(spec, objs)["faces"]["Paint"]
    assert len(plain["cells"]) == 1 and "base" not in plain  # a flat grid is one cell without a base
    fd = autoparts.fit_original(spec, objs, d)["faces"]["Paint"]
    assert fd["base"] == "99999" and fd["regions"] == ["Shell"]
    assert sorted({c["patch"] for c in fd["cells"]}) == [-1, 0, 1]  # no cell crosses a patch border
    regs = parts_split.regions(objs, ["Shell"], [], d)
    assert [w for w, _ in regs[0].groups()] == ["without Patternable Surfaces", "Patternable Surface 1",
                                                "Patternable Surface 2"]
    # the print paints the second area only: the first stays the clean part's subfile
    files = parts_split.build("99999", "Thing", "99999p01.dat", regs, [(0, 2, ["3 4 0 0 0 1 0 0 1 0 1"])], {}, None, [])
    assert [n for n, _ in files.subfiles] == ["s\\99999s01.dat", "s\\99999s02.dat", "s\\99999s03.dat"]
    assert [n for n, _ in files.pattern] == ["s\\99999p01s03.dat"]
    assert [r.split()[-1] for r in files.refs] == ["s\\99999s01.dat", "s\\99999s02.dat", "s\\99999p01s03.dat"]


def test_frozen_base_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(bases, "bases_dir", lambda: str(tmp_path / "bases"))
    assert bases.load("99999") is None and bases.stamp("99999") is None
    saved = bases.save("99999", {"keys": ["Shell"], "patch": {"Shell": [0, -1]}})
    assert bases.load("99999")["frozen"] == saved["frozen"] and bases.stamp("99999")
    bases.delete("99999")
    assert bases.load("99999") is None


def test_paint_clipping_a_corner_is_a_speck(tmp_path):
    """Paint bled past an island's edge clips the next triangles: more px than a speck, but
    a small share of them, so the share rule leaves it out (and keeping it by hand overrides)."""
    objs = grid()
    # (20 px a cell) the rows 0..4, and a dot round the corner of (7, 7): under 1% of the paint, as bled paint is
    a = png(tmp_path / "a.png", [(2, 2, 158, 98), (139, 139, 143, 143)], size=160)
    prints = [{"texture": "a", "path": a, "place": None}]
    loose = bases.compute(objs, ["Shell"], prints, speck_px=8, speck_share=0)
    assert (7, 7) in cells_of(loose["patch"]["Shell"]) and len(loose["patches"]) == 2
    d = bases.compute(objs, ["Shell"], prints, speck_px=8)
    assert cells_of(d["patch"]["Shell"]) == {(r, c) for r in range(5) for c in range(8)}
    assert not d["patches"][0]["kept"]
    dot = [i for i, p in enumerate(loose["patch"]["Shell"]) if p == 1]
    kept = bases.compute(objs, ["Shell"], prints, speck_px=8, edits={"Shell": {"add": dot}})
    assert [p["kept"] for p in kept["patches"]] == [False, True]


def test_thin_lines_on_large_triangles_are_print(tmp_path):
    """A crack across a mould of few, large triangles covers little of them, but it is the print:
    left out as a speck, the part was saved without it (issue #66)."""
    objs = grid(2)
    a = png(tmp_path / "a.png", [(20, 100, 380, 106)], size=400)
    d = bases.compute(objs, ["Shell"], [{"texture": "a", "path": a, "place": None}])
    assert cells_of(d["patch"]["Shell"], 2) == {(0, 0), (0, 1)}
    assert d["patches"][0]["px"] == d["prints"][0]["px"] and d["prints"][0]["outside"] == 0
    # beside a print that is not ticked, it is measured against its own paint
    b = png(tmp_path / "b.png", [(0, 0, 400, 400)], size=400)
    d = bases.compute(objs, ["Shell"], [{"texture": "b", "path": b, "place": None, "used": False},
                                        {"texture": "a", "path": a, "place": None}])
    assert cells_of(d["patch"]["Shell"], 2) == {(0, 0), (0, 1)}


def test_atlas_padding_is_no_print(tmp_path):
    """One colour laid round every UV island clips the triangles at their edges (issue #77): it does
    not join the mould into one patch, which is then left out as a speck with every print on it."""
    objs = grid()
    uv = objs["Shell"].uvs
    uv[:] = 0.3 + uv * 0.4  # the island fills the middle of the texture
    image = Image.new("RGBA", (400, 400), (190, 190, 190, 255))
    ImageDraw.Draw(image).rectangle((122, 122, 277, 277), fill=(0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((160, 160, 199, 199), fill=(20, 20, 20, 255))
    p = tmp_path / "pad.png"
    image.save(p)
    prints = [{"texture": "pad", "path": str(p), "place": None}]
    d = bases.compute(objs, ["Shell"], prints)
    assert len(d["patches"]) == 1 and 0 < d["patches"][0]["tris"] < 40
    # a print that covers its island and the texture round it is still one
    Image.new("RGBA", (400, 400), (190, 190, 190, 255)).save(tmp_path / "all.png")
    full = bases.compute(objs, ["Shell"], [{"texture": "all", "path": str(tmp_path / "all.png"), "place": None}])
    assert full["share"] == pytest.approx(1.0)


def test_an_empty_base_made_on_its_own_is_made_again(tmp_path, monkeypatch):
    monkeypatch.setattr(bases, "bases_dir", lambda: str(tmp_path))
    assert bases.missing("1")
    keep = {"keys": ["Shell"], "patch": {"Shell": [-1, -1]}}
    bases.save("1", {**keep, "auto": True})
    assert bases.missing("1")
    bases.save("1", {**keep, "auto": True, "padding": True})  # by 0.35.0, which left thin prints out
    assert bases.missing("1")
    bases.save("1", {**keep, "auto": True, "padding": True, "thin": True})  # nothing is printed: not made over and over
    assert not bases.missing("1")
    bases.save("1", {**keep, "auto": False})
    assert not bases.missing("1")
