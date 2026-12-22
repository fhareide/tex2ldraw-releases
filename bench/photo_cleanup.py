"""Can an image model (Nano Banana) turn a photo of a print into flat artwork that we can trace?

    python -m bench.photo_cleanup make  [--out DIR]          photos, prompts and a page to work from
    python -m bench.photo_cleanup score [--out DIR] [ROUND]  score results/ROUND/01.png ... (default nb)

The photos are made from LEGO's own artwork (perspective, a curved head, uneven light, glare, blur,
noise, JPEG), so the right answer is known exactly. LEGO's pictures of the elements are only 192 px
and hide half of a head; they are kept beside the photos (NN_small.jpg) for a harder round.

`make` also writes a round called "straightened": each photo with its perspective undone by the
known camera and its plastic keyed out by colour, with no model. It stands for a user who clicks the
corners by hand. A model is worth its trouble where it beats that.

A result is first laid over the artwork (move, scale, turn, slight skew), as a user would place it.
    kept      share of the artwork's outlines with an outline of the result within 1% of its size
    true      share of the result's outlines with one of the artwork's as near; low = invented or moved
    lost      separate places where the artwork's outlines are missing
    extra     separate places with outlines the artwork doesn't have
    overlap   printed area both have / printed area either has
    colour    median colour difference (Lab) where both are printed
"""
from __future__ import annotations

import argparse
import glob
import html
import os
from dataclasses import dataclass

import cv2
import numpy as np

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples", "textures")
KEY = (255, 0, 255)
SIZE = 640          # long side of the images compared
PHOTO = (1200, 1600)  # height, width

PROMPT = """Redraw only the printed decoration in this photo as flat artwork, seen straight on.

The part is {plastic} plastic. Fill everything that is bare plastic, and everything outside the part, with plain magenta (#FF00FF).

- Remove perspective, curvature, lighting, reflections, shadows, blur and noise.
- Use only flat, solid colours with sharp edges. No gradients, texture, or added outlines.
- Keep every shape, its position and its proportions exactly as printed.
- Do not add, complete, tidy up or leave out any detail. Copy lettering stroke by stroke.
- Show the whole print once, centred and upright, with nothing else in the picture."""


@dataclass
class Case:
    texture: str
    element: str
    plastic: str
    rgb: tuple[int, int, int]
    shape: str = "flat"     # or "head": the print projected straight onto a cylinder
    turn: float = 0.0       # degrees the part is turned / tipped / rolled from straight on
    tip: float = 0.0
    roll: float = 0.0
    note: str = ""


CASES = [
    Case("1000481_0_VME_11003068_LEG_Top_1", "6223076", "yellow", (242, 205, 55), turn=18, tip=-28, roll=6, note="simple shapes"),
    Case("1000521_0_VME_11003068_LEG_Top_1", "6001512", "white", (240, 240, 238), turn=-20, tip=-25, roll=-5, note="hair-thin lines"),
    Case("1002998_0_VME_11003245_LEG_Front_1", "6253136", "orange", (254, 138, 24), turn=28, tip=-12, roll=3, note="shapes in shapes"),
    Case("1045168_0_VME_11200954_LEG_deko_1", "6549064", "white", (240, 240, 238), turn=10, tip=-32, roll=12, note="dense detail"),
    Case("1084631_0_VME_11215392_2DP_Top_1", "6617496", "red", (201, 26, 9), turn=-15, tip=-30, roll=-8, note="small lettering"),
    Case("1028302_0_VME_11003960_LEG_Top_1", "6422792", "reddish brown", (88, 42, 18), turn=14, tip=-34, roll=4, note="face, fine hands"),
    Case("1000042_0_VME_11003814_LEG_Front_1", "6214108", "light grey", (160, 165, 169), turn=-24, tip=-8, roll=-3, note="torso, thin lines on grey"),
    Case("1086424_0_VME_11003814_2DP_Front_1", "6643748", "black", (27, 32, 37), turn=20, tip=-10, roll=5, note="torso, dark plastic"),
    Case("1041779_0_VME_11003626_2DP_Front_1", "6524411", "light nougat (skin colour)", (246, 200, 165), "head", 12, -6, 3, "beard on a curved head"),
    Case("1000023_0_VME_11003626_2DP_Front_1", "6154064", "light nougat (skin colour)", (246, 200, 165), "head", -14, -5, -4, "faint wrinkles on a curved head"),
]


def artwork(case: Case) -> np.ndarray:
    """The texture (RGBA), cropped to its print with a margin."""
    from tex2ldraw import builder_app
    fn = case.texture + ".png"
    dirs = [SAMPLES, *builder_app.textures_dirs()]
    path = next((p for d in dirs if os.path.isfile(p := os.path.join(d, fn))), None)
    if path is None:
        builder_app.import_decoration(case.texture.split("_")[0])
        path = os.path.join(builder_app.textures_dir(), fn)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"{path}: not an image with transparency")
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    ys, xs = np.nonzero(img[..., 3] > 127)
    pad = max(2, round(0.04 * max(np.ptp(xs), np.ptp(ys))))
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    return img[ys.min():ys.max() + 2 * pad + 1, xs.min():xs.max() + 2 * pad + 1]


def fit_size(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    k = size / max(img.shape[:2])
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


def on(img: np.ndarray, rgb) -> np.ndarray:
    a = img[..., 3:].astype(np.float32) / 255
    return (img[..., :3] * a + np.array(rgb, np.float32) * (1 - a)).clip(0, 255).astype(np.uint8)


def _rot(turn: float, tip: float, roll: float) -> np.ndarray:
    (a, b, c) = np.radians([turn, tip, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ rx @ ry


def photo_map(case: Case, h: int, w: int):
    """For each photo pixel: where it looks on the artwork (x, y in pixels; nan off the part) and how
    much the surface there faces the light (0-1), from a ray per pixel."""
    H, W = PHOTO
    m = max(h, w) / 2
    hx, hy = w / 2 / m, h / 2 / m          # the print's half size, long side = 1
    R = _rot(case.turn, case.tip, case.roll)
    dist, focal = 5.0, 5.0 * H * 0.33
    py, px = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.stack([(px - W / 2) / focal, (py - H / 2) / focal, np.ones_like(px)], -1) @ R
    o = np.array([0, 0, -dist]) @ R        # camera in the part's frame, the print facing -z
    light = np.array([-0.45, -0.65, -0.6]) @ R
    light /= np.linalg.norm(light)
    if case.shape == "head":
        r = 1.18 * hx                      # the print wraps to where the head turns away
        o = o - np.array([0, 0, r])        # nearest point of the head where a flat print would be
        a = d[..., 0] ** 2 + d[..., 2] ** 2
        b = 2 * (o[0] * d[..., 0] + o[2] * d[..., 2])
        disc = b * b - 4 * a * (o[0] ** 2 + o[2] ** 2 - r * r)
        t = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.nan)
        p = o + d * t[..., None]
        n = np.stack([p[..., 0] / r, np.zeros_like(t), p[..., 2] / r], -1)
        inside = np.abs(p[..., 1]) < hy + 0.35 * hx
    else:
        t = -o[2] / d[..., 2]
        p = o + d * t[..., None]
        n = np.broadcast_to(np.array([0, 0, -1.0]), p.shape)
        inside = (np.abs(p[..., 0]) < hx + 0.12) & (np.abs(p[..., 1]) < hy + 0.12)
    face = np.nan_to_num((n @ light).clip(0, 1))
    half = light - d / np.linalg.norm(d, axis=-1, keepdims=True)
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    shine = np.nan_to_num((n * half).sum(-1).clip(0, 1)) ** 60
    x, y = (p[..., 0] * m + w / 2).astype(np.float32), (p[..., 1] * m + h / 2).astype(np.float32)
    x[~inside], y[~inside] = np.nan, np.nan
    return x, y, face, shine


def take_photo(case: Case, art: np.ndarray, seed: int):
    """(photo RGB, the artwork's x and y seen at each pixel)."""
    rng = np.random.default_rng(seed)
    h, w = art.shape[:2]
    x, y, face, shine = photo_map(case, h, w)
    ok = np.isfinite(x)
    flat = on(art, case.rgb).astype(np.float32)
    part = cv2.remap(flat, np.where(ok, x, -9), np.where(ok, y, -9), cv2.INTER_AREA if w > 900 else cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=case.rgb)
    H, W = PHOTO
    gy, gx = np.mgrid[0:H, 0:W] / np.array([H, W]).reshape(2, 1, 1)
    glow = np.exp(-((gx - 0.36) ** 2 + (gy - 0.3) ** 2) / 0.02)   # a lamp's soft reflection
    shade = (0.5 + 0.5 * face)[..., None] * (1.08 - 0.3 * gx - 0.12 * gy)[..., None]
    lit = part * shade + 255 * (0.35 * shine + 0.16 * glow)[..., None]
    table = np.array([176, 158, 138]) * (1.05 - 0.35 * gx - 0.15 * gy)[..., None]
    soft = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 1.0)[..., None]
    shadow = cv2.GaussianBlur(np.roll(ok.astype(np.float32), (26, 20), (0, 1)), (0, 0), 22)[..., None]
    img = lit * soft + table * (1 - 0.45 * shadow) * (1 - soft)
    img = cv2.GaussianBlur(img, (0, 0), 1.5) * np.array([1.04, 1.0, 0.93])  # focus, warm light
    grain = cv2.GaussianBlur(rng.normal(0, 1, img.shape).astype(np.float32), (0, 0), 0.8)
    return (img + 9 * grain).clip(0, 255).astype(np.uint8), x, y


def straighten(photo: np.ndarray, x: np.ndarray, y: np.ndarray, case: Case, shape) -> np.ndarray:
    """The photo back on the artwork's grid by the known camera, bare plastic keyed out by colour."""
    h, w = shape
    ok = np.isfinite(x) & (x > -2) & (x < w + 2) & (y > -2) & (y < h + 2)
    k = min(1.0, SIZE / max(h, w))
    H, W = round(h * k), round(w * k)
    ix, iy = (x[ok] * k).round().astype(int).clip(0, W - 1), (y[ok] * k).round().astype(int).clip(0, H - 1)
    out, n = np.zeros((H, W, 3)), np.zeros((H, W))
    np.add.at(out, (iy, ix), photo[ok])
    np.add.at(n, (iy, ix), 1)
    hole = (n == 0).astype(np.uint8)
    img = cv2.inpaint((out / np.maximum(n, 1)[..., None]).astype(np.uint8), hole, 3, cv2.INPAINT_TELEA)
    img = cv2.bilateralFilter(img, 7, 30, 5)
    lab = _lab(img)
    # The plastic's shade changes over the part: a smooth surface through the pixels most like it.
    gy, gx = np.mgrid[0:H, 0:W] / max(H, W)
    A = np.stack([np.ones_like(gx), gx, gy, gx * gx, gx * gy, gy * gy], -1).reshape(-1, 6)
    L, ref = lab.reshape(-1, 3), _lab(np.uint8([[case.rgb]]))[0, 0]
    off = np.linalg.norm(L[:, 1:] - ref[1:], axis=1) + 0.4 * np.abs(L[:, 0] - ref[0])
    use = off <= np.percentile(off, 35)
    for _ in range(6):
        fit = np.linalg.lstsq(A[use], L[use], rcond=None)[0]
        off = np.linalg.norm(L - A @ fit, axis=1)
        use = off < 9
        if use.sum() < 500:
            break
    out = img.copy()
    out[(off < 13).reshape(H, W)] = KEY
    return out


# -- scoring -----------------------------------------------------------------
def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def keyed(rgb: np.ndarray) -> np.ndarray:
    """Where a result is printed: everything not its magenta (which models only roughly hit)."""
    f = rgb.astype(np.float32)
    like = (f[..., 0] > 150) & (f[..., 2] > 150) & (f[..., 1] < 110) & (np.abs(f[..., 0] - f[..., 2]) < 70)
    if like.mean() < 0.01:
        return np.ones(rgb.shape[:2], bool)
    key = np.median(rgb[like], axis=0)
    return np.linalg.norm(_lab(rgb) - _lab(np.uint8([[key]])), axis=-1) > 40


def outlines(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the clear outlines, those and the faint ones). Clear ones are looked for among the other
    picture's faint ones, so an outline near the limit isn't lost to a little softness."""
    img = rgb.copy()
    img[~mask] = KEY
    lab = (_lab(cv2.bilateralFilter(img, 5, 25, 3)) * [2.0, 1.0, 1.0] + [0, 128, 128]).clip(0, 255).astype(np.uint8)
    return tuple(np.maximum.reduce([cv2.Canny(lab[..., c].copy(), lo, hi) for c in range(3)]) > 0
                 for lo, hi in ((30, 75), (10, 25)))


def spots(edges: np.ndarray, near: float) -> int:
    """How many separate places a set of stray outline pixels is, leaving out specks."""
    k = 2 * round(near) + 1
    n, lab = cv2.connectedComponents(cv2.dilate(edges.astype(np.uint8), np.ones((k, k), np.uint8)))
    return int((np.bincount(lab[edges], minlength=n)[1:] > 2.5 * near).sum())


def _warp(img, M, shape, flags=cv2.INTER_AREA, value=0):
    return cv2.warpAffine(img, M.astype(np.float32), (shape[1], shape[0]), flags=flags | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=value)


def place(truth: np.ndarray, result: np.ndarray) -> np.ndarray:
    """2x3 matrix taking the artwork's pixels to the result's, by the best overlap of the printed areas."""
    def box(m):
        ys, xs = np.nonzero(m)
        return (*np.percentile(xs, [0.2, 99.8]), *np.percentile(ys, [0.2, 99.8])) if len(xs) else None
    t, r = box(truth), box(result)
    if r is None:
        raise ValueError("nothing but background in the result")
    sx, sy = (r[1] - r[0]) / (t[1] - t[0]), (r[3] - r[2]) / (t[3] - t[2])
    whole = (result.shape[1] / truth.shape[1], result.shape[0] / truth.shape[0])
    starts = [np.array([[sx, 0, r[0] - sx * t[0]], [0, sy, r[2] - sy * t[2]]]),
              np.array([[whole[0], 0, 0], [0, whole[1], 0]])]

    def overlap(M):
        w = _warp(result.astype(np.uint8), M, truth.shape, cv2.INTER_NEAREST) > 0
        return (w & truth).sum() / max(1, (w | truth).sum())
    best = max(starts, key=overlap)
    for blur in (31, 11, 5):
        for start in (*starts, best):
            try:
                _, M = cv2.findTransformECC(
                    cv2.GaussianBlur(truth.astype(np.float32), (blur, blur), 0),
                    cv2.GaussianBlur(result.astype(np.float32), (blur, blur), 0), start.astype(np.float32),
                    cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
            except cv2.error:
                continue
            u, v = M[:, 0], M[:, 1]
            skew = abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
            if skew < 0.12 and overlap(M) > overlap(best):   # more than 7 degrees is a wrong drawing
                best = M
    return best


def score(art: np.ndarray, result: np.ndarray, tolerance: float = 0.01) -> tuple[dict, np.ndarray]:
    """(the measures, the result laid over the artwork's grid)."""
    art = fit_size(art)
    result = fit_size(result)
    tmask, rgb = art[..., 3] > 127, on(art, KEY)
    M = place(tmask, keyed(result))
    laid = _warp(result, M, tmask.shape, cv2.INTER_LINEAR, KEY)
    rmask = keyed(laid)
    (a, a_faint), (b, b_faint) = outlines(rgb, tmask), outlines(laid, rmask)
    ys, xs = np.nonzero(tmask)
    near = tolerance * max(np.ptp(xs), np.ptp(ys))
    far = lambda e: cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 5)  # noqa: E731
    both = tmask & rmask
    de = np.linalg.norm(_lab(rgb) - _lab(laid), axis=-1)[both]
    lost = a & (far(b_faint) > near) if b_faint.any() else a
    extra = b & (far(a_faint) > near)
    return {"kept": 1 - float(lost.sum() / max(1, a.sum())),
            "true": 1 - float(extra.sum() / b.sum()) if b.any() else 0.0,
            "lost": spots(lost, near), "extra": spots(extra, near),
            "overlap": float(both.sum() / max(1, (tmask | rmask).sum())),
            "colour": float(np.median(de)) if de.size else 99.0}, laid


# -- files -------------------------------------------------------------------
def read(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"can't read {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.dtype != np.uint8:
        img = (img / 257).astype(np.uint8)
    if img.shape[2] == 4:
        return on(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA), KEY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write(path: str, rgb: np.ndarray, *params) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), list(params)):
        raise OSError(f"can't write {path}")


STYLE = """<!doctype html><meta charset=utf-8><style>body{font:15px system-ui;margin:24px;max-width:1300px;color:#222;background:#fafafa}
section{display:flex;gap:18px;margin:0 0 28px;align-items:flex-start}img{max-width:100%;border:1px solid #ccc}pre{white-space:pre-wrap;
background:#fff;border:1px solid #ccc;padding:12px;margin:8px 0}td,th{padding:6px 10px;text-align:left;vertical-align:top}td img{width:250px}
button{font:inherit;padding:6px 14px}</style>"""


def make(out: str) -> None:
    from tex2ldraw import builder_app
    page = [STYLE, "<title>Photo cleanup test</title><h1>Photo cleanup test</h1><p>For each photo: start a new chat in the Gemini app "
            "with image generation, attach the photo, paste the prompt, and save the <b>first</b> picture it makes (full size) as "
            "<code>results/nb/01.png</code>, <code>02.png</code> and so on. Then run "
            "<code>python -m bench.photo_cleanup score</code>.</p>"]
    for i, case in enumerate(CASES, 1):
        art = artwork(case)
        photo, x, y = take_photo(case, art, i)
        n = f"{i:02d}"
        write(f"{out}/photos/{n}.jpg", photo, cv2.IMWRITE_JPEG_QUALITY, 82)
        write(f"{out}/artwork/{n}.png", on(art, KEY))
        shot = read(f"{out}/photos/{n}.jpg")
        write(f"{out}/results/straightened/{n}.png", straighten(shot, x, y, case, art.shape[:2]))
        prompt = PROMPT.format(plastic=case.plastic)
        os.makedirs(f"{out}/prompts", exist_ok=True)
        with open(f"{out}/prompts/{n}.txt", "w", encoding="utf8") as f:
            f.write(prompt)
        try:
            small = builder_app.image("element", case.element)
        except Exception as e:  # noqa: BLE001 - optional, the test works without
            small = None
            print(f"{n}: no small picture ({type(e).__name__})")
        if small:
            os.makedirs(f"{out}/photos_small", exist_ok=True)
            with open(f"{out}/photos_small/{n}.jpg", "wb") as f:
                f.write(small[0])
        page.append(f"<section><div style='flex:1'><h2>{n} · {html.escape(case.note)}</h2><a href='photos/{n}.jpg'>"
                    f"<img src='photos/{n}.jpg'></a></div><div style='flex:1'><h2>&nbsp;</h2><button onclick=\"const r=document."
                    f"createRange();r.selectNodeContents(this.nextElementSibling);const s=getSelection();s.removeAllRanges();"
                    f"s.addRange(r);document.execCommand('copy');this.textContent='Copied'\">Copy prompt</button>"
                    f"<pre>{html.escape(prompt)}</pre></div></section>")
        print(f"{n} {case.note}")
    os.makedirs(f"{out}/results/nb", exist_ok=True)
    with open(f"{out}/index.html", "w", encoding="utf8") as f:
        f.write("\n".join(page))
    print(f"\nOpen {out}/index.html")


def score_round(out: str, name: str) -> list:
    rows = []
    for i, case in enumerate(CASES, 1):
        files = [p for p in sorted(glob.glob(f"{glob.escape(out)}/results/{glob.escape(name)}/{i:02d}.*"))
                 if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
        if not files:
            continue
        try:
            s, laid = score(artwork(case), read(files[0]))
        except ValueError as e:
            print(f"{i:02d}: {e}")
            continue
        write(f"{out}/laid/{name}/{i:02d}.png", laid)
        rows.append((i, case, s))
    return rows


def report(out: str, name: str) -> None:
    rows = score_round(out, name)
    if not rows:
        raise SystemExit(f"No results in {out}/results/{name} (01.png, 02.png, ...)")
    base = {i: s for i, _, s in score_round(out, "straightened")} if name != "straightened" else {}
    print(f"{'':<36}{'kept':>6}{'true':>6}{'lost':>6}{'extra':>7}{'overlap':>9}{'colour':>8}" + ("   straightened: kept  true" if base else ""))
    line = lambda s: f"{s['kept']:>6.0%}{s['true']:>6.0%}{s['lost']:>6.0f}{s['extra']:>7.0f}{s['overlap']:>9.0%}{s['colour']:>8.1f}"  # noqa: E731
    page = [STYLE, f"<title>{html.escape(name)}</title><h1>Round “{html.escape(name)}”</h1><p>kept: outlines of the artwork found in the "
            "result · true: outlines of the result that are in the artwork (low = invented or moved) · colour: median Lab difference</p>"
            "<table><tr><th><th>Photo<th>Result, laid over<th>Artwork<th>Scores"]
    for i, case, s in rows:
        b = base.get(i)
        print(f"{i:02d} {case.note:<33}{line(s)}" + (f"{b['kept']:>21.0%}{b['true']:>6.0%}" if b else ""))
        extra = f"<br><br>Straightened by hand:<br>kept {b['kept']:.0%}, true {b['true']:.0%}" if b else ""
        page.append(f"<tr><td>{i:02d}<br>{html.escape(case.note)}<td><img src='photos/{i:02d}.jpg'><td><img src='laid/{name}/{i:02d}.png'>"
                    f"<td><img src='artwork/{i:02d}.png'><td>kept {s['kept']:.0%}<br>true {s['true']:.0%}<br>lost places {s['lost']}<br>extra places {s['extra']}<br>overlap {s['overlap']:.0%}"
                    f"<br>colour {s['colour']:.1f}{extra}")
    mean = {k: float(np.mean([s[k] for _, _, s in rows])) for k in rows[0][2]}
    print(f"{f'mean of {len(rows)}':<36}{line(mean)}")
    if len(rows) < len(CASES):
        print(f"{len(CASES) - len(rows)} of {len(CASES)} missing")
    with open(f"{out}/report-{name}.html", "w", encoding="utf8") as f:
        f.write("\n".join(page) + "</table>")
    print(f"\nOpen {out}/report-{name}.html")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("make", "score"))
    ap.add_argument("round", nargs="?", default="nb")
    ap.add_argument("--out", default=os.path.join("out", "photo_cleanup"))
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    make(out) if a.command == "make" else report(out, a.round)


if __name__ == "__main__":
    main()
