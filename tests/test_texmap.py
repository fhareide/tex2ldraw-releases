"""A flat print written as a texture (LDraw's TEXMAP) with its faces as the fallback."""
import io
import types

import numpy as np
from PIL import Image

from tex2ldraw.ldraw_out import FacePlacement, Texmap, face_lines, part_text
from tex2ldraw.pipeline import Options, placed_image
from tex2ldraw.ui.server import App


def test_part_text_wraps_the_faces_in_a_texmap_block():
    faces = ["3 0 0 0 0 10 0 0 0 0 10"]
    tm = Texmap("my tile.png", np.array([[-10, 0, 10], [10, 0, 10], [-10, 0, -10]], float),
                ["4 16 -10 0 10 10 0 10 10 0 -10 -10 0 -10"])
    text, n = part_text([("Pattern", faces)], title="t", name="x.dat", texmap=tm)
    lines = text.splitlines()
    start = lines.index('0 !TEXMAP START PLANAR -10 0 10 10 0 10 -10 0 -10 "my tile.png"')
    # the textured face, turned round like every face (the part is BFC CERTIFY CCW)
    assert lines[start + 1] == "0 !: 4 16 -10 0 -10 10 0 -10 10 0 10 -10 0 10"
    assert lines[start + 2] == "0 !TEXMAP FALLBACK"
    end = lines.index("0 !TEXMAP END")
    body = [l for l in lines[start + 3:end] if l and not l.startswith("0 ")]
    assert body == ["3 0 0 0 10 10 0 0 0 0 0"] and n == 1
    assert not any(l.startswith(("3 ", "4 ")) for l in lines[end:])
    # without it nothing changes
    assert "TEXMAP" not in part_text([("Pattern", faces)], title="t", name="x.dat")[0]


def test_the_texmaps_picture_is_the_print_as_placed_and_its_corners_the_frames(tmp_path):
    img = np.zeros((20, 40, 4), np.uint8)
    img[:, :, 3] = 255
    img[:, :20, 0] = 255  # left half red
    path = str(tmp_path / "p.png")
    Image.fromarray(img, "RGBA").save(path)
    opt = Options()
    rgb, alpha = placed_image(path, opt)
    assert rgb.shape == (20, 40, 3) and rgb[10, 5, 0] == 255 and rgb[10, 35, 0] == 0
    place = FacePlacement.tile_top(2, 1)
    res = types.SimpleNamespace(work_w=400, work_h=200)
    at = lambda p: place.map(np.asarray(p, float), 400, 200)
    assert App._texmap({}, "x.dat", path, opt, (0, 0, 0, 0), res, lambda p, c: at(p), at) == (None, [])
    tm, pics = App._texmap({"texmap": True}, "x.dat", path, opt, (0, 0, 0, 0), res, lambda p, c: at(p), at)
    # the picture's top left, top right and bottom left: the tile seen from above, its front nearest
    assert np.allclose(tm.points, [[-20, 0, 10], [20, 0, 10], [-20, 0, -10]])
    assert tm.png == "x.png" and len(tm.lines) == 1 and tm.lines[0].startswith("4 16 ")
    (pic,) = pics
    assert pic["name"] == "textures/x.png" and pic["kind"] == "texture"
    assert Image.open(io.BytesIO(pic["data"])).size == (40, 20)
    # a sticker: the picture on its outline, not on the whole frame
    ring = np.array([[50, 0], [350, 0], [400, 100], [350, 200], [50, 200], [0, 100]], float)
    tm, _ = App._texmap({"texmap": True}, "x.dat", path, opt, (0, 0, 0, 0), res, lambda p, c: at(p), at, ring)
    assert len(tm.lines) >= 2
    pts = np.array([l.split()[2:] for l in tm.lines if l.startswith("3 ")], float).reshape(-1, 3)
    assert pts[:, 0].min() == -20 and pts[:, 0].max() == 20


def test_read_texmaps_gives_the_textured_faces_with_their_place_in_the_picture():
    from tex2ldraw.ldraw_out import read_texmaps
    tm = Texmap("x.png", np.array([[-10, 0, 10], [10, 0, 10], [-10, 0, -10]], float),
                ["4 16 -10 0 10 10 0 10 10 0 -10 -10 0 -10"])
    text, _ = part_text([("Pattern", ["3 0 0 0 0 10 0 0 0 0 10"])], title="t", name="x.dat", texmap=tm)
    (m,) = read_texmaps(text)
    assert m["png"] == "x.png" and m["tris"].shape == (2, 3, 3) and m["uvs"].shape == (2, 3, 2)
    at = {tuple(p): tuple(uv) for p, uv in zip(m["tris"].reshape(-1, 3), m["uvs"].reshape(-1, 2))}
    # top left, top right and bottom right of the picture
    assert at[(-10, 0, 10)] == (0, 0) and at[(10, 0, 10)] == (1, 0) and at[(10, 0, -10)] == (1, 1)
    assert read_texmaps(part_text([("Pattern", [])], title="t", name="x.dat")[0]) == []


def test_planar_points_keep_the_pictures_place_when_its_sides_are_not_square():
    from tex2ldraw.ldraw_out import planar_points, read_texmaps
    o, across, down = np.array([1.0, 2, 3]), np.array([10.0, 0, 0]), np.array([4.0, 0, -8])  # skewed
    # square sides: the picture's own corners
    assert np.allclose(planar_points(o, across, [0, 0, -8]), [o, o + across, o + [0, 0, -8]])
    pts = planar_points(o, across, down)
    corners = np.array([o, o + across, o + across + down, o + down])
    line = "4 16 " + " ".join(f"{v:g}" for v in corners.ravel())
    text, _ = part_text([("Pattern", [])], title="t", name="x.dat", texmap=Texmap("x.png", pts, [line], digits=6))
    (m,) = read_texmaps(text)
    got = {tuple(np.round(p, 3)): tuple(np.round(uv, 3)) for p, uv in zip(m["tris"].reshape(-1, 3), m["uvs"].reshape(-1, 2))}
    want = dict(zip([tuple(np.round(c, 3)) for c in corners], [(0, 0), (1, 0), (1, 1), (0, 1)]))
    assert got == want
    import pytest
    with pytest.raises(ValueError):
        planar_points(o, across, across * 2)


def test_a_print_on_flat_faces_is_one_texture_block_per_face():
    from tex2ldraw.ldraw_out import cell_texmaps, read_texmaps
    from tex2ldraw.surfaces import Cell
    # a 100 x 50 px frame: its left half on a top face (y = 0), cut in two cells, its right half
    # on a face sloping down from it
    top = np.array([[0.2, 0, -10], [0, 0, 0], [0, 0.2, 5]], float)       # x = 0.2 px - 10, z = 0.2 py + 5
    slope = np.array([[0.2, 0, -10], [0.1, 0, -5], [0, 0.2, 5]], float)  # y = 0.1 (px - 50)
    sq = lambda x0, x1: np.array([[x0, 0], [x1, 0], [x1, 50], [x0, 50]], float)
    cells = [Cell(sq(0, 25), top), Cell(sq(25, 50), top + 1e-5), Cell(sq(50, 100), slope)]
    maps = cell_texmaps(cells, "p.png", (100, 50))
    assert len(maps) == 2 and [len(m.lines) for m in maps] == [4, 2]
    text, n = part_text([("Pattern", ["3 0 0 0 0 10 0 0 0 0 10"])], title="t", name="x.dat", texmap=maps)
    lines = text.splitlines()
    # the first block has no fallback, the last one has the faces as its
    assert [l.split()[2] for l in lines if l.startswith("0 !TEXMAP")] == ["START", "END", "START", "FALLBACK", "END"]
    assert n == 1 and sum(l.startswith("3 ") for l in lines) == 1
    a, b = read_texmaps(text)
    for m, cs in ((a, cells[:2]), (b, cells[2:])):
        for p, uv in zip(m["tris"].reshape(-1, 3), m["uvs"].reshape(-1, 2)):
            px = uv * [100, 50]  # where the block says the corner is in the picture: where the cell has it
            assert min(np.abs(c.points([px])[0] - p).max() for c in cs) < 5e-3
    # a cell mapped in pieces: one block, by the map nearest to them all
    bent = Cell(sq(0, 50), top, pieces=[(sq(0, 25), top), (sq(25, 50), top + [[0, 0, 0.01], [0, 0, 0], [0, 0, 0]])])
    (m,) = cell_texmaps([bent], "p.png", (100, 50))
    assert len(m.lines) == 2


def test_the_texmaps_picture_is_the_upscaled_print_when_upscale_is_on(tmp_path, monkeypatch):
    from tex2ldraw import upscale
    monkeypatch.setattr(upscale, "models_dir", lambda: str(tmp_path / "models"))
    img = np.zeros((20, 40, 4), np.uint8)
    img[:, :, 3] = 255
    img[:, :20, 0] = 255  # left half red
    path = str(tmp_path / "p.png")
    Image.fromarray(img, "RGBA").save(path)
    size = lambda pic: Image.open(io.BytesIO(pic["data"])).size
    assert size(App._picture("x.png", path, Options(), (0, 0, 0, 0))) == (40, 20)
    big = App._picture("x.png", path, Options(upscale="fast"), (0, 0, 0, 0))
    assert size(big) == (160, 80) and big["name"] == "textures/x.png"
    px = np.asarray(Image.open(io.BytesIO(big["data"])))
    assert px[40, 20, 0] > 200 and px[40, 140, 0] < 50  # the same picture, larger
    # padded: the padding grows with the print, so the frame stays the same
    assert size(App._picture("x.png", path, Options(), (2, 0, 2, 5))) == (44, 25)
    assert size(App._picture("x.png", path, Options(upscale="fast"), (2, 0, 2, 5))) == (176, 100)
