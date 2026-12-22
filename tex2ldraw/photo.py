"""A photo of a printed flat part made into a texture: the print straightened by the four corners of the
printed face, and reduced to the colours the user points at. The bare plastic is one of them, made the
part's own colour (16) in the vectorizer's colour list.

In between, the straightened picture can go through an image model by hand (PROMPT) and come back: the
framing stays, so it lands on the part as the photo does (nanobanana.py sends it, for users with a key).
Minifig heads are unrolled first, from one photo or several (photo_head.py). Other curved parts are not handled.
"""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np

MIN_SIDE, MAX_SIDE = 800, 1600   # long side of the straightened picture, px
MAX_STUDS = 48

PROMPT = """Redraw this printed LEGO part as clean flat artwork. It is already seen straight on: keep the exact framing, and every shape's position and proportions.

- Use only flat, solid colours with sharp edges. No gradients, shadows, reflections, texture or noise. Where one colour fades into another, use one clean edge.
- Keep the bare plastic as one flat colour, up to the edges of the picture.
- Keep dots and thin lines separate.
- Do not add, complete, tidy up or leave out anything. Where lettering is unreadable, copy the marks as they are. Do not invent words."""


HEAD_PROMPT = PROMPT.replace("It is already seen straight on:", "It is a minifig head's print, already unrolled flat:")
assert HEAD_PROMPT != PROMPT
PADDED = "\n- The white bands at the edges of the picture are not part of the print. Leave them as they are."
RATIOS = [(1, 1), (5, 4), (4, 3), (3, 2), (16, 9), (21, 9), (4, 1), (8, 1)]   # wide; the models' own, and turned


def frame(x: float, z: float) -> tuple[int, int]:
    """The narrowest picture shape image models make that an x by z part fits in without losing height
    (width, for a tall part): a 2 x 1 part goes in a 21:9 one, with white bands at its sides."""
    wide = max(x, z) / min(x, z)
    r = next((r for r in RATIOS if r[0] / r[1] >= wide - 0.01), RATIOS[-1])
    return r if x >= z else r[::-1]


def pad(rgb: np.ndarray, x: float, z: float) -> tuple[np.ndarray, str]:
    """(the straightened picture in that shape, the prompt for it)."""
    h, w = rgb.shape[:2]
    a, b = frame(x, z)
    if abs(np.log((a / b) / (x / z))) < 0.01:
        return rgb, PROMPT
    W, H = max(w, round(h * a / b)), max(h, round(w * b / a))
    out = np.full((H, W, 3), 255, np.uint8)
    out[(H - h) // 2:(H - h) // 2 + h, (W - w) // 2:(W - w) // 2 + w] = rgb
    return out, PROMPT + PADDED


def decode(data: str | bytes) -> np.ndarray:
    """RGB of a picture (its bytes, or a data: URL), turned as the camera was held, on white."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    raw = base64.b64decode(data.split(",", 1)[-1]) if isinstance(data, str) else data
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGBA")
    except UnidentifiedImageError:
        raise ValueError("This kind of picture can't be read. Save it as JPEG or PNG first (iPhone HEIC photos too).") from None
    return np.array(Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB"))


def data_url(img: np.ndarray) -> str:
    ok, png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA if img.shape[2] == 4 else cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("the picture could not be written")
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()


def _convex(q: np.ndarray) -> bool:
    """Clockwise on screen, with a real turn at each corner: top left, top right, bottom right, bottom left."""
    a, b = np.roll(q, -1, 0) - q, np.roll(q, -2, 0) - np.roll(q, -1, 0)
    return bool((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0.02 * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)).all())


def straighten(rgb: np.ndarray, corners, x: float, z: float) -> np.ndarray:
    """The part's top seen straight on, x studs wide and z high. corners: its top left, top right,
    bottom right and bottom left in the photo, as shares (0-1) of the photo's width and height."""
    if not (0 < x <= MAX_STUDS and 0 < z <= MAX_STUDS):
        raise ValueError(f"The size must be between 0 and {MAX_STUDS} studs")
    h, w = rgb.shape[:2]
    q = np.asarray(corners, np.float64)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError("Four corners are needed")
    q = q * [w, h]
    if not _convex(q):
        raise ValueError("The corners cross each other: put 1 at the top left, then 2, 3 and 4 clockwise")
    side = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)   # top, right, bottom, left
    if side.min() < 8:
        raise ValueError("The corners are too close together")
    px = max(side[0] / x, side[2] / x, side[1] / z, side[3] / z)   # photo px per stud
    long = float(np.clip(px * max(x, z), MIN_SIDE, MAX_SIDE))
    W, H = max(1, round(long * x / max(x, z))), max(1, round(long * z / max(x, z)))
    k = long / (px * max(x, z))
    if k < 0.7:   # a big photo is made smaller first, or thin lines would break up
        rgb = cv2.resize(rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
        q = q * [rgb.shape[1] / w, rgb.shape[0] / h]
    # corners lie on pixel edges, warpPerspective counts from pixel centres
    M = cv2.getPerspectiveTransform((q - 0.5).astype(np.float32),
                                    np.float32([[0, 0], [W, 0], [W, H], [0, H]]) - 0.5)
    return cv2.warpPerspective(rgb, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def fit(rgb: np.ndarray, x: float, z: float) -> np.ndarray:
    """A cleaned-up picture back in the part's proportions, without the white bands pad added."""
    h, w = rgb.shape[:2]
    a, b = frame(x, z)
    if abs(np.log((w / h) / (a / b))) < abs(np.log((w / h) / (x / z))):
        if abs(np.log((w / h) / (a / b))) < 0.05:
            cw, ch = min(w, round(w * (x / z) / (a / b))), min(h, round(h * (a / b) / (x / z)))
            rgb = rgb[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw]
            h, w = rgb.shape[:2]
    if abs(np.log((w / h) / (x / z))) > 0.12:
        raise ValueError(f"This picture is {w} x {h}, which is not the shape of a {x:g} x {z:g} part. "
                         "Ask for the same framing as the picture you gave.")
    long = min(MAX_SIDE, max(MIN_SIDE, w, h))
    size = (max(1, round(long * x / max(x, z))), max(1, round(long * z / max(x, z))))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if size[0] < w else cv2.INTER_CUBIC)


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _samples(lab: np.ndarray, points) -> list[tuple[int, int, np.ndarray]]:
    """(x, y, Lab colour around it) of each point, given as shares of the width and height."""
    h, w = lab.shape[:2]
    out = []
    for fx, fy in points:
        px, py = int(np.clip(fx * w, 0, w - 1)), int(np.clip(fy * h, 0, h - 1))
        out.append((px, py, np.median(lab[max(0, py - 2):py + 3, max(0, px - 2):px + 3].reshape(-1, 3), axis=0)))
    return out


def flatten(rgb: np.ndarray, colours) -> np.ndarray:
    """Every pixel in one of the colours pointed at (the bare plastic is one of them: the vectorizer's
    colour list makes it 16).

    The soft edge between two colours passes through ones that can be a third's (black to orange goes by
    red). So a colour that lies between two others only counts close to pixels clearly of it."""
    if not len(colours):
        return rgb
    h, w = rgb.shape[:2]
    lab = _lab(cv2.bilateralFilter(rgb, 9, 30, 5))
    colours = [c for *_, c in _samples(lab, colours)]
    off = np.stack([np.linalg.norm(lab - c, axis=-1) for c in colours])
    reach = 2 * round(0.008 * max(h, w)) + 1

    def between(c, a, b):
        t = float(np.clip((c - a) @ (b - a) / max(1e-6, (b - a) @ (b - a)), 0, 1))
        return 0.15 < t < 0.85 and np.linalg.norm(a + t * (b - a) - c) < 35
    for i, c in enumerate(colours):
        if any(between(c, colours[j], colours[k]) for j in range(len(colours)) for k in range(j) if i not in (j, k)):
            others = [np.linalg.norm(c - o) for j, o in enumerate(colours) if j != i and np.linalg.norm(c - o) > 12]
            sure = (off[i] < min(24, 0.5 * min(others, default=48))).astype(np.uint8)
            sure = cv2.morphologyEx(sure, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            off[i] += 60 * (cv2.dilate(sure, np.ones((reach, reach), np.uint8)) == 0)
    # each pixel by its surroundings' vote, which evens out noise along the edges
    pick = np.stack([cv2.GaussianBlur(np.minimum(o, 100), (0, 0), 0.0012 * max(h, w)) for o in off]).argmin(0)
    flat = cv2.cvtColor(np.float32(colours)[None], cv2.COLOR_LAB2RGB)[0]
    return (flat * 255).round().clip(0, 255).astype(np.uint8)[pick]


def to_clipboard(png: bytes) -> None:
    """A PNG on the system's clipboard as a picture, to paste into a chat."""
    import os
    import shutil
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "picture.png")
        with open(path, "wb") as f:
            f.write(png)
        if sys.platform == "darwin":
            cmd = ["osascript", "-e", "on run argv", "-e", "set the clipboard to (read (POSIX file (item 1 of argv)) as \u00abclass PNGf\u00bb)",
                   "-e", "end run", path]
        elif sys.platform == "win32":
            cmd = ["powershell", "-NoProfile", "-STA", "-Command",
                   "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; $i = [Drawing.Image]::FromFile($env:T2L_PICTURE); "
                   "[Windows.Forms.Clipboard]::SetImage($i); $i.Dispose()"]
        elif shutil.which("wl-copy") and os.environ.get("WAYLAND_DISPLAY"):
            cmd = ["wl-copy", "--type", "image/png"]
        elif shutil.which("xclip"):
            cmd = ["xclip", "-selection", "clipboard", "-t", "image/png", "-i", path]
        else:
            raise ValueError("The picture can't be copied here. Use Show picture file.")
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        # output is not captured: xclip and wl-copy stay behind to serve the clipboard, and would hold the pipe
        done = subprocess.run(cmd, input=png if cmd[0] == "wl-copy" else None, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              env={**os.environ, "T2L_PICTURE": path}, timeout=30, **flags)
        if done.returncode:
            raise ValueError("The picture can't be copied here. Use Show picture file.")
