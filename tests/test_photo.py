import io
import json
import urllib.error

import cv2
import numpy as np
import pytest
from PIL import Image

from tex2ldraw import photo


def _print(w=400, h=400):
    """Tan plastic, a black ring with tan inside, a red block at the top left."""
    img = np.full((h, w, 3), (215, 190, 130), np.uint8)
    cv2.circle(img, (w // 2, h // 2), 90, (20, 20, 20), 16)
    cv2.rectangle(img, (40, 30), (110, 80), (200, 20, 20), -1)
    return img


def _photo(flat, quad, size=(900, 700)):
    h, w = flat.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(quad))
    return cv2.warpPerspective(flat, M, size, flags=cv2.INTER_AREA, borderValue=(240, 240, 240))


@pytest.mark.parametrize("x,z", [(2, 2), (4, 2), (1, 2)])
def test_a_photo_is_straightened_by_its_corners(x, z):
    flat = _print(200 * x, 200 * z) if min(x, z) > 1 else _print(400, 800)
    quad = [[210, 120], [650, 150], [760, 600], [120, 560]]
    got = photo.straighten(_photo(flat, quad), np.array(quad) / [900, 700], x, z)
    assert got.shape[1] / got.shape[0] == pytest.approx(x / z, abs=0.01)
    want = cv2.resize(flat, got.shape[1::-1], interpolation=cv2.INTER_AREA)
    off = np.abs(cv2.GaussianBlur(got, (9, 9), 0).astype(int) - cv2.GaussianBlur(want, (9, 9), 0)).max(-1)
    assert np.mean(off > 60) < 0.01


def test_a_large_photo_keeps_to_the_size_limit():
    got = photo.straighten(np.zeros((4000, 6000, 3), np.uint8), [[.1, .1], [.9, .1], [.9, .9], [.1, .9]], 2, 1)
    assert got.shape[:2] == (photo.MAX_SIDE // 2, photo.MAX_SIDE)


@pytest.mark.parametrize("corners", [
    [[.1, .1], [.9, .9], [.9, .1], [.1, .9]],     # crossed
    [[.9, .1], [.1, .1], [.1, .9], [.9, .9]],     # anticlockwise: would come out mirrored
    [[.1, .1], [.9, .1], [.9, .9]],
    [[.5, .5], [.501, .5], [.501, .501], [.5, .501]],
])
def test_corners_that_make_no_part_are_refused(corners):
    with pytest.raises(ValueError):
        photo.straighten(np.zeros((500, 500, 3), np.uint8), corners, 2, 2)


def test_a_soft_noisy_print_takes_only_the_colours_pointed_at():
    orange, black, red, tan = (235, 145, 30), (25, 20, 20), (200, 40, 40), (215, 200, 140)
    img = np.full((800, 800, 3), tan, np.uint8)
    cv2.rectangle(img, (60, 60), (740, 740), orange, -1)
    cv2.circle(img, (300, 300), 120, black, 24)       # its soft edge to orange passes by red
    cv2.rectangle(img, (520, 520), (640, 640), red, -1)
    for x in range(120, 680, 24):
        cv2.circle(img, (x, 690), 5, black, -1)       # a dotted line
    want = img.copy()
    soft = cv2.GaussianBlur(img, (0, 0), 3) + np.random.default_rng(0).normal(0, 6, img.shape)
    # each colour where it is: orange, black, red, and the plastic
    out = photo.flatten(soft.clip(0, 255).astype(np.uint8), [(0.375, 0.375), (0.375, 0.225), (0.725, 0.725), (0.02, 0.02)])
    assert len(np.unique(out.reshape(-1, 3), axis=0)) == 4
    printed = np.abs(out.astype(int) - tan).max(-1) > 12
    is_red = printed & (np.abs(out[..., :3].astype(int) - red).max(-1) < 30)
    assert not is_red[:510].any() and is_red[525:635, 525:635].all()   # no red ring round the black one
    assert not printed[:50].any() and printed[70:730, 70:730].all()
    dark = (out[..., :3].max(-1) < 90) & printed
    n, _ = cv2.connectedComponents(dark[680:701].astype(np.uint8))
    assert n - 1 == len(range(120, 680, 24))                           # the dots stay apart
    assert np.abs(out[printed][:, :3].astype(int) - want[printed]).max(-1).__lt__(40).mean() > 0.97


def test_a_cleaned_picture_must_have_the_parts_shape():
    assert photo.fit(np.zeros((1024, 1024, 3), np.uint8), 2, 2).shape == (1024, 1024, 3)
    assert photo.fit(np.zeros((768, 1408, 3), np.uint8), 4, 2).shape[:2] == (704, 1408)
    with pytest.raises(ValueError, match="1344 x 768"):
        photo.fit(np.zeros((768, 1344, 3), np.uint8), 2, 2)


def test_a_phone_photo_is_turned_as_it_was_held():
    img = Image.new("RGB", (60, 40), "red")
    exif = img.getexif()
    exif[0x0112] = 6   # held upright
    out = io.BytesIO()
    img.save(out, "JPEG", exif=exif)
    assert photo.decode(out.getvalue()).shape == (60, 40, 3)
    with pytest.raises(ValueError, match="HEIC"):
        photo.decode(b"not a picture")


def test_the_dialogs_steps_end_in_a_texture_of_the_colours_clicked():
    from tex2ldraw.ui.server import App
    app = App.__new__(App)
    quad = [[210, 120], [650, 150], [760, 600], [120, 560]]
    shot = photo.data_url(_photo(_print(), quad))
    a = app.api_photo_straighten({"data": shot, "corners": (np.array(quad) / [900, 700]).tolist(), "x": 2, "z": 2})
    assert "flat artwork" in a["prompt"]
    b = app.api_photo_fit({"data": a["image"], "x": 2, "z": 2})
    c = photo.decode(app.api_photo_colours({"data": b["image"], "points": [[0.02, 0.98], [0.175, 0.125]]})["image"])
    assert len(np.unique(c.reshape(-1, 3), axis=0)) == 2
    assert (photo.decode(app.api_photo_colours({"data": b["image"], "points": []})["image"]) == photo.decode(b["image"])).all()


@pytest.mark.parametrize("x,z,shape,bands", [(2, 2, (1, 1), False), (2, 1, (21, 9), True), (1, 2, (9, 21), True), (4, 1, (4, 1), False), (6, 1, (8, 1), True)])
def test_a_part_goes_to_the_model_in_a_shape_it_makes_and_comes_back(x, z, shape, bands):
    assert photo.frame(x, z) == shape
    long = 1200
    flat = np.zeros((long * z // max(x, z), long * x // max(x, z), 3), np.uint8)
    flat[:, :flat.shape[1] // 2] = (200, 30, 30)
    sent, prompt = photo.pad(flat, x, z)
    assert sent.shape[1] / sent.shape[0] == pytest.approx(shape[0] / shape[1], rel=0.01)
    assert ("white bands" in prompt) == bands
    back = photo.fit(cv2.resize(sent, None, fx=1.3, fy=1.3), x, z)   # the model's own size
    want = cv2.resize(flat, back.shape[1::-1])
    assert np.mean(np.abs(back.astype(int) - want).max(-1) > 60) < 0.01


@pytest.fixture
def google(monkeypatch):
    """Google's API with no network: what was asked, and the answer to give."""
    from tex2ldraw import nanobanana, net
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(nanobanana, "_keyring", lambda: None)
    monkeypatch.setattr(nanobanana, "_key", None)

    class Fake:
        asked, answer, status = [], {}, 200

        def open(self, req, timeout=None):
            self.asked.append(req)
            raw = io.BytesIO(json.dumps(self.answer).encode())
            if self.status != 200:
                raise urllib.error.HTTPError(req.full_url, self.status, "", {}, raw)
            return raw
    fake = Fake()
    fake.asked = []
    monkeypatch.setattr(net, "opener", fake)
    return fake


def _app():
    from tex2ldraw.ui.server import App
    return App.__new__(App)


def test_without_a_key_nothing_is_sent(google):
    img = photo.data_url(_print())
    j = _app().api_photo_straighten({"data": img, "corners": [[0, 0], [1, 0], [1, 1], [0, 1]], "x": 2, "z": 2})
    assert j["key"]["connected"] is False
    with pytest.raises(ValueError, match="key first"):
        _app().api_photo_ai({"data": img, "x": 2, "z": 2})
    assert google.asked == []


def test_a_key_is_checked_with_google_before_it_is_kept(google):
    key = "test-key-" + "x" * 20
    google.status, google.answer = 400, [{"error": {"code": 400, "message": "API key not valid. Please pass a valid API key."}}]
    body = {"key": key}
    with pytest.raises(ValueError, match="refused the key"):
        _app().api_photo_key(body)
    assert key not in str(body)   # a failed request is saved for bug reports
    google.status, google.answer = 200, {"models": []}
    assert _app().api_photo_key({"key": key}) == {"connected": True, "env": False, "session_only": True, "price": "$0.05"}
    assert key not in google.asked[-1].full_url and google.asked[-1].headers["X-goog-api-key"] == key
    assert _app().api_photo_key({"forget": True})["connected"] is False


def test_the_picture_is_sent_once_and_the_answer_fitted(google, monkeypatch):
    from tex2ldraw import nanobanana
    monkeypatch.setattr(nanobanana, "_key", "k")
    made = photo.data_url(np.full((900, 2100, 3), (10, 200, 30), np.uint8)).split(",")[1]
    draft = photo.data_url(np.zeros((90, 210, 3), np.uint8)).split(",")[1]
    google.answer = {"steps": [{"type": "thought", "summary": [{"type": "image", "data": draft}]},
                               {"type": "model_output", "content": [{"type": "text", "text": "Here"}, {"type": "image", "data": made}]}]}
    out = photo.decode(_app().api_photo_ai({"data": photo.data_url(np.zeros((400, 800, 3), np.uint8)), "x": 2, "z": 1})["image"])
    assert out.shape[1] == 2 * out.shape[0] and (out[5, 5] == (10, 200, 30)).all()
    assert len(google.asked) == 1
    sent = json.loads(google.asked[0].data)
    assert sent["response_format"]["aspect_ratio"] == "21:9" and sent["input"][1]["mime_type"] == "image/png"
    google.answer = {"steps": [], "output_text": "I can't help with that."}
    with pytest.raises(ValueError, match="no picture. It said: I can't"):
        _app().api_photo_ai({"data": photo.data_url(np.zeros((400, 800, 3), np.uint8)), "x": 2, "z": 1})
    google.status, google.answer = 429, {"error": {"message": "Quota exceeded"}}
    with pytest.raises(ValueError, match="billing"):
        _app().api_photo_ai({"data": photo.data_url(np.zeros((400, 800, 3), np.uint8)), "x": 2, "z": 1})
    assert len(google.asked) == 3   # never tried again by itself


# --- parts with a flat print face (flatparts.py) ---------------------------------------
@pytest.fixture
def photo_part(tmp_path, monkeypatch):
    """flatparts.ensure with its own settings folder, and what it registers forgotten afterwards."""
    from tex2ldraw import autoparts, flatparts
    from tex2ldraw.ldraw_lib import find_file
    if not find_file("3754.dat"):
        pytest.skip("needs the LDraw library")
    monkeypatch.setattr(autoparts, "cache_dir", lambda: str(tmp_path))
    made = []

    def ensure(part):
        made.append(flatparts.PREFIX + part)
        return flatparts.ensure(part)
    yield ensure
    for d in made:
        autoparts.unregister(d)


def test_the_axes_of_a_face_read_the_right_way_round():
    from tex2ldraw.flatparts import axes
    for n, right, down in [((0, -1, 0), (1, 0, 0), (0, 0, -1)), ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
                           ((0, 0, 1), (-1, 0, 0), (0, 1, 0)), ((0, -.6, -.8), (1, 0, 0), (0, .8, -.6))]:
        u, v = axes(np.array(n, float))
        assert np.allclose(u, right) and np.allclose(v, down)


@pytest.mark.parametrize("part,x,z", [("3754", 6, 6), ("3004", 2, 1.2), ("26603", 3, 2), ("3039", 2, 1.414), ("4215a", 4, 3.6)])
def test_a_print_covers_the_face_of_the_real_part(photo_part, part, x, z):
    from tex2ldraw import flatparts, surfaces
    p = flatparts.parts()[part]
    assert (p["x"], p["z"]) == pytest.approx((x, z), abs=0.01)
    spec = photo_part(part)
    face = spec.faces[0][0]
    s = surfaces.SURFACES[f"{spec.kind}-{face.lower()}"]()
    corners = np.concatenate([c.poly for c in s.cells])
    assert np.allclose([corners.min(0), corners.max(0)], [[0, 0], [512, 512]], atol=0.1)
    o, u, v = (np.array(p[k]) for k in ("origin", "u", "v"))
    for c in s.cells:   # each corner is where its place in the picture says
        want = o + np.outer(c.poly[:, 0] / 512, u) + np.outer(c.poly[:, 1] / 512, v)
        assert np.allclose(c.points(c.poly), want, atol=0.01)


def test_a_photo_part_leaves_legos_own_mapping_alone_and_is_there_next_time(photo_part):
    import os

    from tex2ldraw import autoparts, flatparts, lego_parts, plain_part, surfaces
    before = lego_parts.BY_PART["3004"], surfaces.CURVED_PARTS["11003004"]
    photo_part("3004")
    assert (lego_parts.BY_PART["3004"], surfaces.CURVED_PARTS["11003004"]) == before
    assert flatparts._used() == ["3004"]
    # the list is kept apart from the fits, and a file there that is no fit doesn't stop the rest
    fits = autoparts.cache_dir()
    assert not [n for n in os.listdir(fits) if n.endswith(".json")] and plain_part.parts() == []
    with open(os.path.join(fits, "other.json"), "w") as f:
        f.write('["3004"]')
    assert plain_part.parts() == []
    assert flatparts.real("photo-3004") == "3004" and flatparts.real("3004") == "3004"
    with pytest.raises(ValueError, match="not in the list"):
        flatparts.ensure("../3004")


# --- a part by its Rebrickable link ------------------------------------------------------
@pytest.mark.parametrize("text,number", [
    ("https://rebrickable.com/parts/3754pr0008/brick-1-x-6-x-5-with-hieroglyphs-and-minifig-print/", "3754pr0008"),
    ("rebrickable.com/parts/3754pr0008", "3754pr0008"), (" 3754pr0008 ", "3754pr0008"),
    ("https://evil.example/rebrickable.com/parts/3754pr0008/", None), ("https://rebrickable.com/sets/5958-1/", None), ("", None)])
def test_the_part_number_of_a_link(text, number):
    from tex2ldraw import rebrickable
    if number:
        assert rebrickable.part_number(text) == number
    else:
        with pytest.raises(ValueError, match="Paste the link"):
            rebrickable.part_number(text)


def test_a_part_is_matched_to_the_one_to_print_on():
    from tex2ldraw.flatparts import match
    assert match("3754") == "photo-3754" and match("3068b") == "11003068"
    assert match("3068") == match("3068c") == "11003068"   # another variant's number
    assert match("nothing1", "3754") == "photo-3754"
    assert match("37") is None and match("") is None


def test_a_link_gives_the_part_its_pictures_and_keywords(monkeypatch):
    from tex2ldraw import rebrickable
    cdn = "https://cdn.rebrickable.com/media/parts/"
    answers = {"/lego/parts/3754pr0008/": {"part_num": "3754pr0008", "name": "Brick 1 x 6 x 5 with Hieroglyphs and Minifig Print",
                                           "year_from": 1998, "year_to": 1998, "print_of": "3754", "part_img_url": cdn + "ldraw/19/a.png",
                                           "external_ids": {"BrickLink": ["3754px2"]}},
               "/lego/parts/3754pr0008/colors/": {"results": [{"color_id": 19, "color_name": "Tan", "num_sets": 1, "part_img_url": cdn + "photos/19/b.jpg"},
                                                              {"color_id": 1, "color_name": "Blue", "num_sets": 0, "part_img_url": cdn + "ldraw/19/a.png"}]},
               "/lego/parts/3754pr0008/colors/19/sets/": {"results": [{"set_num": "5958-1"}]}}
    monkeypatch.setattr(rebrickable, "_request", lambda path, params=None: answers[path])
    with pytest.raises(ValueError, match="Connect Rebrickable"):
        _app().api_photo_link({"link": "3754pr0008"})
    monkeypatch.setattr(rebrickable, "connected", lambda: True)
    monkeypatch.setattr(rebrickable, "resolve", lambda n: None)
    monkeypatch.setattr(rebrickable, "library_part", lambda n: None)
    j = _app().api_photo_link({"link": "https://rebrickable.com/parts/3754pr0008/x/"})
    assert j["design"] == "photo-3754" and j["print"] == "Hieroglyphs and Minifig" and j["have"] is None
    assert [i["kind"] for i in j["images"]] == ["photo", "render"]
    assert j["keywords"] == ["Rebrickable 3754pr0008", "BrickLink 3754px2", "Set 5958"]
    assert (j["color"], j["years"]) == ("Tan", "1998")
    assert [p["site"] for p in j["pages"]] == ["Rebrickable", "BrickLink"]
    assert rebrickable.other_page("Rebrickable", j["part"]) == "https://rebrickable.com/parts/3754pr0008"


@pytest.mark.parametrize("url", ["http://cdn.rebrickable.com/a.jpg", "https://cdn.rebrickable.com.evil.example/a.jpg", "file:///etc/passwd", "https://127.0.0.1/a"])
def test_only_rebrickables_pictures_are_fetched(url, google):
    from tex2ldraw import rebrickable
    with pytest.raises(ValueError, match="Not a picture"):
        rebrickable.picture(url)
    assert google.asked == []
