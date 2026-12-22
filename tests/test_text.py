"""Recognised text redrawn from font outlines (text.py), with the OCR step stubbed."""
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from tex2ldraw import text as text_mod
from tex2ldraw.colors import load_ldconfig
from tex2ldraw.pipeline import Options, build_mesh, quantize_image
from tex2ldraw.score import mesh_check

COLORS = load_ldconfig()
FONT = next((n for n in ("Arial Bold", "Arial Black", "Verdana Bold", "Helvetica Bold") if n in text_mod.installed()), None)
needs_font = pytest.mark.skipif(FONT is None, reason="none of the test fonts is installed")


@needs_font
def test_glyph_strokes_are_straight():
    g = text_mod.glyph(text_mod.installed()[FONT], "H", (10, 20, 60, 100), tol=0.5)
    assert g.is_valid and g.area > 0
    x0, y0, x1, y1 = g.bounds
    assert (x0, y0, x1, y1) == pytest.approx((10, 20, 60, 100))
    # an H is all horizontal and vertical edges
    xs, ys = np.asarray(g.exterior.coords).T
    assert np.all((np.abs(np.diff(xs)) < 1e-9) | (np.abs(np.diff(ys)) < 1e-9))


def _hi(path, lean=0.0):
    """Black HI on white, the letters' edges a little wavy (like a scan)."""
    im = Image.new("RGBA", (240, 120), (255, 255, 255, 255))
    f = ImageFont.truetype(text_mod.installed()[FONT], 90)
    ImageDraw.Draw(im).text((30, 10), "HI", font=f, fill=(0, 0, 0, 255))
    a = np.asarray(im).copy()
    rows = np.arange(a.shape[0])
    for y in rows:  # shift each row by up to a pixel
        a[y] = np.roll(a[y], int(round(np.sin(y / 5.0))), axis=0)
    Image.fromarray(a).save(path)


@pytest.fixture
def fake_ocr(monkeypatch):
    def read(rgb):
        H, W = rgb.shape[:2]
        return [(np.float32([[0.05 * W, 0.02 * H], [0.95 * W, 0.02 * H], [0.95 * W, 0.98 * H], [0.05 * W, 0.98 * H]]),
                 "HI", 0.99)]
    monkeypatch.setattr(text_mod, "_ocr", read)


@needs_font
def test_text_becomes_font_outlines(tmp_path, fake_ocr):
    p = str(tmp_path / "hi.png")
    _hi(p)
    opt = Options(text=True, text_font=FONT, colors=2)
    q = quantize_image(p, opt, COLORS)
    res = build_mesh(q, opt, COLORS)
    (w,) = res.text
    assert w["text"] == "HI" and w["font"] == FONT and not w["skipped"] and w["fit"] > 0.8
    check = mesh_check(res.faces, res.work_w, res.work_h)
    assert check["open_edges"] == 0 and check["overused_edges"] == 0
    assert check["area_ratio"] == pytest.approx(1.0)
    # the letters' outlines are the font's: only horizontal and vertical edges (no scan wobble)
    codes = res.vectors["codes"]
    bg = max(set(codes), key=codes.count)  # white: the background and the letters' counters
    ink = {i for i, c in enumerate(codes) if c != bg}
    assert ink
    for c in res.vectors["chains"]:
        if c["left"] in ink or c["right"] in ink:
            d = np.abs(np.diff(np.asarray(c["pts"]), axis=0))
            assert np.all((d[:, 0] < 1e-6) | (d[:, 1] < 1e-6))


@needs_font
def test_text_vectors_rebuild_the_same_regions(tmp_path, fake_ocr):
    """The vectors a lettered trace hands the editor build the faces again without errors."""
    p = str(tmp_path / "hi.png")
    _hi(p)
    opt = Options(text=True, text_font=FONT, colors=2)
    q = quantize_image(p, opt, COLORS)
    res = build_mesh(q, opt, COLORS)
    again = build_mesh(q, opt, COLORS, vectors=res.vectors)
    assert again.vector_errors == []
    check = mesh_check(again.faces, again.work_w, again.work_h)
    assert check["open_edges"] == 0 and check["area_ratio"] == pytest.approx(1.0)


@needs_font
def test_unmatched_word_stays_traced(tmp_path, monkeypatch):
    p = str(tmp_path / "hi.png")
    _hi(p)
    monkeypatch.setattr(text_mod, "_ocr", lambda rgb: [(np.float32([[5, 2], [470, 2], [470, 235], [5, 235]]), "HIJK", 0.9)])
    opt = Options(text=True, text_font=FONT, colors=2)
    q = quantize_image(p, opt, COLORS)
    res = build_mesh(q, opt, COLORS)
    (w,) = res.text
    assert w["skipped"] and w["text"] == "HIJK"
    assert mesh_check(res.faces, res.work_w, res.work_h)["open_edges"] == 0


def test_recognition_failure_is_reported(tmp_path, monkeypatch):
    def broken(rgb):
        raise RuntimeError("no models")
    monkeypatch.setattr(text_mod, "_ocr", broken)
    words = text_mod.find_words(np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10), np.int32), 1.0)
    assert len(words) == 1 and "no models" in words[0].skipped


@pytest.mark.parametrize("chars, joined", [("HU", False), ("Hi", True), ("HÜ", True)])
def test_only_a_letters_own_marks_join_it(chars, joined):
    # releases #25: a small x over a U is no part of it (its dot would be, over an i)
    from scipy import ndimage
    m = np.zeros((100, 100), bool)
    m[30:90, 10:30] = True   # first letter
    m[30:90, 50:70] = True   # second letter
    m[10:20, 55:65] = True   # a small mark over the second
    lab, _ = ndimage.label(m)
    boxes = text_mod._letter_boxes(lab, ndimage.find_objects(lab), (0, 0, 100, 100), chars, reach=30)
    assert len(boxes) == 2
    mark = int(lab[15, 60])
    assert (mark in boxes[1][1]) is joined
    assert boxes[1][0][0] == (10 if joined else 30)


def test_a_frame_round_a_one_line_word_is_no_letter():
    # releases #28: the frame's box is centred on the word, but its ink is all outside it
    from scipy import ndimage
    m = np.zeros((200, 300), bool)
    m[10:190, 10:290] = True
    m[20:180, 20:280] = False  # the frame
    m[80:120, 100:120] = True  # two letters
    m[80:120, 150:170] = True
    lab, _ = ndimage.label(m)
    boxes = text_mod._letter_boxes(lab, ndimage.find_objects(lab), (90, 75, 180, 125), "HI", reach=15)
    assert boxes is not None and len(boxes) == 2
    m[95:105, 170:280] = True  # a letter that runs into the frame
    lab, _ = ndimage.label(m)
    assert text_mod._letter_boxes(lab, ndimage.find_objects(lab), (90, 75, 180, 125), "HI", reach=15) is None


@needs_font
def test_any_installed_font_can_be_picked(tmp_path, fake_ocr):
    # releases #27: not only the fonts Auto tries
    every = text_mod.all_fonts(wait=True)
    others = text_mod.other_fonts()
    assert others and not set(others) & set(text_mod.installed())
    curated = {p.lower() for p in text_mod.installed().values()}
    assert all(every[n].lower() not in curated for n in others)
    name = next((n for n in others if "Arial" in n), others[0])
    p = str(tmp_path / "hi.png")
    _hi(p)
    opt = Options(text=True, text_font=name, colors=2)
    res = build_mesh(quantize_image(p, opt, COLORS), opt, COLORS)
    (w,) = res.text
    assert w["font"] == name and w["skipped"] != "font not installed"
