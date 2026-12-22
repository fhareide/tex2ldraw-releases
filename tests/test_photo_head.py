"""Heads in photos (photo_head.py): photos are drawn here from a known texture and camera, so the right answer
is known."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from tex2ldraw import photo, photo_head

YELLOW, BLACK, RED = (240, 200, 40), (25, 20, 20), (190, 40, 40)


def texture(n=1024):
    """A face in LEGO's head texture: eyes, brows, a mouth and a scar on one cheek."""
    t = np.full((n, n, 3), YELLOW, np.uint8)
    k = n / 512
    for x in (212, 300):
        cv2.ellipse(t, (int(x * k), int(220 * k)), (int(14 * k), int(22 * k)), 0, 0, 360, BLACK, -1)
        cv2.line(t, (int((x - 24) * k), int(178 * k)), (int((x + 24) * k), int(172 * k)), BLACK, int(8 * k))
    cv2.ellipse(t, (int(256 * k), int(320 * k)), (int(50 * k), int(24 * k)), 0, 10, 170, RED, int(9 * k))
    cv2.line(t, (int(350 * k), int(260 * k)), (int(380 * k), int(330 * k)), RED, int(7 * k))
    return t


def shoot(pose, w=600, h=500, back=(255, 255, 255)):
    """The photo a camera at that pose takes of the head."""
    img = np.full((h, w, 3), back, np.uint8)
    img[photo_head.silhouette(pose, w, h) > 0] = YELLOW
    t = texture()
    v, u = np.mgrid[:2048, :2048] / 4 + 0.125
    p, n = photo_head._spots(u, v)
    at, c = photo_head.project(p.reshape(-1, 3), pose, w, h)
    eye = np.array([0, 0, -1 / pose["depth"]]) - c
    shows = ((n.reshape(-1, 3) @ photo_head.rotation(pose).T) * eye).sum(1) > 0
    colour = t[(v * 2).astype(int), (u * 2).astype(int)].reshape(-1, 3)
    x, y = at[shows].astype(int).T
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    total, count = np.zeros((h, w, 3)), np.zeros((h, w))
    np.add.at(total, (y[ok], x[ok]), colour[shows][ok])
    np.add.at(count, (y[ok], x[ok]), 1)
    img[count > 0] = (total[count > 0] / count[count > 0][:, None]).round()
    return img


def pose(**kw):
    return {"x": 0.52, "y": 0.49, "size": 0.026, "tilt": 20.0, "lean": 3.0, "turn": 0.0, "depth": 0.003, **kw}


@pytest.fixture(scope="module")
def turned():
    return {t: shoot(pose(turn=float(t))) for t in (28, -30)}


@pytest.mark.parametrize("t", [28, -30])
def test_a_head_is_found_and_its_turn_guessed(turned, t):
    got, off = photo_head.find(turned[t])
    assert off < 0.02 < photo_head.FOUND
    assert abs(got["tilt"] - 20) < 3 and abs(got["lean"] - 3) < 1.5 and abs(got["size"] - 0.026) < 0.0006
    assert abs(photo_head.guess_turn(turned[t], got) - t) <= 2


def test_a_photo_unrolls_to_the_texture_where_it_shows(turned):
    out, unseen = photo_head.join([(turned[28], pose(turn=28.0))])
    want = texture()
    same = np.abs(out.astype(int) - want).max(-1) < 60
    assert same[260:820, 60:620].mean() > 0.985      # the side turned to the camera
    assert 0.05 < unseen < 0.35


def test_a_second_photo_fills_in_the_hidden_side(turned):
    a, b = (turned[28], pose(turn=28.0)), turned[-30]
    got, _ = photo_head.find(b)
    got = photo_head.match(b, got, [a])
    assert abs(got["turn"] + 30) < 2.5
    out, unseen = photo_head.join([a, (b, got)])
    assert unseen < 0.03
    assert (np.abs(out.astype(int) - texture()).max(-1) < 60)[260:820, 40:980].mean() > 0.96


def test_mirroring_fills_the_hidden_side_and_nothing_else(turned):
    a = [(turned[28], pose(turn=28.0))]
    plain, mirrored = photo_head.join(a)[0], photo_head.join(a, mirror=True)[0]
    assert (plain[300:700, 100:500] == mirrored[300:700, 100:500]).all()
    assert (plain[300:700, 900:] != mirrored[300:700, 900:]).any()


def test_no_head_is_not_taken_for_one():
    img = np.full((400, 600, 3), 255, np.uint8)
    assert photo_head.find(img)[1] > photo_head.FOUND
    cv2.rectangle(img, (50, 150), (550, 250), RED, -1)
    assert photo_head.find(img)[1] > photo_head.FOUND


def test_the_dialog_places_unrolls_and_prints_on_the_right_head(turned, monkeypatch):
    from tex2ldraw import rebrickable
    from tex2ldraw.ui.server import App
    app = App.__new__(App)
    a = app.api_photo_head({"data": photo.data_url(turned[28])})
    assert a["found"] and set(a["guide"]) == {"rings", "middle", "outline"}
    b = app.api_photo_head({"data": photo.data_url(turned[-30]), "others": [a]})
    moved = app.api_photo_head({"data": a["data"], "pose": {**a["pose"], "turn": 10}})
    assert set(moved) == {"guide", "view"} and moved["guide"]["middle"] != a["guide"]["middle"]
    out = app.api_photo_unroll({"photos": [a, b], "mirror": False})
    assert out["unseen"] < 0.04 and "unrolled flat" in out["prompt"]
    assert photo.decode(out["image"]).shape == (1024, 1024, 3)
    look = app.api_photo_unroll({"photos": [a, b], "look": True})
    assert photo.decode(look["image"]).shape == (256, 256, 3) and abs(look["unseen"] - out["unseen"]) < 0.02
    with pytest.raises(ValueError):
        app.api_photo_head({"data": a["data"], "pose": {**a["pose"], "turn": float("nan")}})
    heads = {p["design"]: p for p in app.api_photo_parts({}) if p.get("head")}
    monkeypatch.setattr(rebrickable, "resolve", lambda m: {"ldraw": []})
    monkeypatch.setattr(rebrickable, "library_part", lambda p: None)
    for mould, head in (("3626b", "3626b"), ("3626c", "3626c"), ("28621", "28621"), ("3626", "3626c")):
        monkeypatch.setattr(rebrickable, "details", lambda t, m=mould: {"part": m + "pr1", "mould": m, "ldraw": []})
        assert heads[app.api_photo_link({"link": "x"})["design"]]["head"] == head


@pytest.mark.parametrize("name,print_", [
    ("Minifig Head, White Bangs Print [Blocked Open Stud]", "White Bangs"),
    ("Minifig Head Nightwing, Black Eyemask, Smile Print [Blocked Open Stud]", "Nightwing, Black Eyemask, Smile"),
    ("Minifig Head [Plain] [Hollow Stud]", ""), ("Brick 1 x 6 x 5 with Hieroglyphs Print", "Hieroglyphs")])
def test_what_is_on_a_head_is_read_from_its_name(monkeypatch, name, print_):
    from tex2ldraw import rebrickable
    monkeypatch.setattr(rebrickable, "connected", lambda: True)
    monkeypatch.setattr(rebrickable, "_get", lambda path, params=None: {"part_num": "3626bpr1", "name": name} if path.endswith("pr1/") else {})
    assert rebrickable.details("3626bpr1")["print"] == print_


def test_only_known_sites_open_for_more_photos():
    from tex2ldraw import rebrickable
    assert rebrickable.other_page("BrickLink", "3626px27").endswith("?P=3626px27")
    for site, part in (("BrickLink", "3626&x=1"), ("Evil", "3626"), ("BrickOwl", "../x")):
        with pytest.raises(ValueError):
            rebrickable.other_page(site, part)
