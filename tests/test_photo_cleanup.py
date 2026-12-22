"""The photo cleanup bench tells a faithful result from one with details lost, invented or moved."""
import cv2
import numpy as np
import pytest

from bench import photo_cleanup as pc



@pytest.fixture(scope="module")
def art():
    """A made-up torso print: a badge, thin lines on grey and a belt."""
    a = np.zeros((560, 420, 4), np.uint8)
    ink, gold, dark = (30, 30, 34, 255), (240, 190, 40, 255), (90, 95, 100, 255)
    cv2.ellipse(a, (210, 130), (90, 48), 0, 0, 360, gold, -1)
    cv2.ellipse(a, (210, 130), (90, 48), 0, 0, 360, ink, 6)
    cv2.fillPoly(a, [np.array([[150, 130], [185, 112], [210, 128], [235, 112], [270, 130], [210, 158]])], ink)
    for x, y in ((60, 215), (225, 215), (75, 300), (230, 300)):
        cv2.line(a, (x, y), (x + 120, y + 30), dark, 5)
    for x in (110, 210, 310):
        cv2.line(a, (x, 60 if x != 210 else 190), (x, 385), dark, 4)
    cv2.rectangle(a, (20, 410), (400, 500), gold, -1)
    cv2.rectangle(a, (20, 410), (400, 500), ink, 6)
    for x in (55, 120, 265, 330):
        cv2.rectangle(a, (x, 428), (x + 40, 482), ink, 5)
    cv2.circle(a, (212, 455), 34, dark, -1)
    cv2.circle(a, (212, 455), 34, ink, 5)
    return a


def framed(img, size=(1024, 1024), k=0.7, turn=0.0, key=(250, 8, 245)):
    """As a model would return it: other size and framing, magenta a little off, JPEG."""
    flat = pc.on(img, key)
    h, w = flat.shape[:2]
    s = k * size[0] / max(h, w)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), turn, s)
    M[:, 2] += [size[1] / 2 - w / 2, size[0] / 2 - h / 2]
    out = cv2.warpAffine(flat, M, size[::-1], flags=cv2.INTER_AREA, borderValue=key)
    return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1)


def test_faithful(art):
    for kw in ({}, {"turn": 3}, {"size": (768, 1376), "k": 0.9}):
        s, _ = pc.score(art, framed(art, **kw))
        assert s["kept"] > 0.97 and s["true"] > 0.97 and s["overlap"] > 0.95 and s["colour"] < 5, (kw, s)
        assert s["lost"] == s["extra"] == 0, (kw, s)


def test_lost_detail(art):
    a = art.copy()
    a[int(0.72 * a.shape[0]):, :, 3] = 0   # the belt
    s, _ = pc.score(art, framed(a))
    assert s["kept"] < 0.8 and s["lost"] >= 1, s


def test_invented_detail(art):
    a = art.copy()
    h, w = a.shape[:2]
    for i in range(6):
        cv2.circle(a, (int(w * (0.2 + 0.12 * i)), int(h * 0.62)), w // 28, (200, 20, 20, 255), -1)
        cv2.circle(a, (int(w * (0.2 + 0.12 * i)), int(h * 0.62)), w // 60, (255, 255, 255, 255), -1)
    s, _ = pc.score(art, framed(a))
    assert s["extra"] >= 5, s


def test_moved_detail(art):
    a = art.copy()
    h = a.shape[0]
    y = int(0.72 * h)
    a[y:] = np.roll(a[y:], int(0.05 * a.shape[1]), axis=1)
    s, _ = pc.score(art, framed(a))
    assert s["kept"] < 0.93 and s["lost"] >= 3 and s["extra"] >= 3, s


def test_another_print(art):
    face = np.zeros((300, 420, 4), np.uint8)
    for x in (120, 300):
        cv2.circle(face, (x, 60), 20, (20, 20, 20, 255), -1)
    cv2.ellipse(face, (210, 170), (110, 70), 0, 20, 160, (150, 60, 40, 255), 7)
    s, _ = pc.score(art, framed(face))
    assert s["kept"] < 0.5 and s["overlap"] < 0.5, s


def test_empty(art):
    with pytest.raises(ValueError):
        pc.score(art, np.full((512, 512, 3), pc.KEY, np.uint8))
