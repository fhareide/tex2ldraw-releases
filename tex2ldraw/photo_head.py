"""Photos of a printed minifig head unrolled into LEGO's own head texture (surfaces.LEGO_HEAD), so the print
goes on the head as LEGO's textures do.

The head is round, so its outline in the photo tells where the camera was, all but how far the head is turned
(`find`). The turn comes from the face, which is mostly the same left and right (`guess_turn`), and the user
corrects it. With the camera known, each pixel of the texture is looked up in the photo where its spot on the
head shows (`unroll`). One photo shows at most half of the head and rarely all of its front, so several can be
joined (`match`, `join`).

A pose is a dict: x, y (the head's middle, as shares of the photo's width and height), size (LDU to shares of
the photo's long side), tilt (seen from above: positive), lean and turn (degrees), depth (how strong the
perspective is; 1 / the camera's distance in LDU).
"""
from __future__ import annotations

import cv2
import numpy as np

from . import surfaces

SIZE = 1024                 # side of the finished texture, px
MIDDLE = np.array([0, 10.0, 0])
# (radius, y) of a real head from its stud to its neck, LDU: LEGO's own model of 3626. LDraw's is a little shorter.
PROFILE = [(6.4, -4.25), (6.4, -0.1), (8.5, 0.0), (10.7, 0.6), (12.0, 1.4), (12.65, 2.7), (13.1, 4.1), (13.1, 17.4),
           (12.3, 18.8), (11.4, 20.2), (8.2, 21.2), (8.2, 24.2)]
MOST = 12                   # photos of one head
SQUARE = 0.3                # cosine of the steepest angle a spot may be seen at and still be used
TURN_MAX = 75


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def rotation(pose: dict) -> np.ndarray:
    (cy, sy), (cp, sp), (cr, sr) = ((np.cos(a), np.sin(a)) for a in np.radians([-pose["turn"], pose["tilt"], pose["lean"]]))
    return (np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]))


def project(points: np.ndarray, pose: dict, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """(where points on the head (LDU) show in a w by h photo, px; their positions seen from the camera)."""
    c = (points - MIDDLE) @ rotation(pose).T
    k = pose["size"] * max(w, h) / (1 + pose["depth"] * c[:, 2])
    return np.c_[k * c[:, 0] + pose["x"] * w, k * c[:, 1] + pose["y"] * h], c


def _ring(r: float, y: float, n: int = 48) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[r * np.sin(a), np.full(n, y), -r * np.cos(a)]


_RINGS = [_ring(r, y) for r, y in PROFILE]


def silhouette(pose: dict, w: int, h: int, taller: float = 0) -> np.ndarray:
    """taller: how much higher than LEGO's model the stud is, LDU (moulds differ)."""
    m = np.zeros((h, w), np.uint8)
    rings = [project(p, pose, w, h)[0] for p in [_RINGS[0] - [0, taller, 0], *_RINGS[1:]]]
    for a, b in zip(rings[:-1], rings[1:]):
        hull = cv2.convexHull(np.float32(np.r_[a, b])) * 16 - 8   # px edges to cv2's px centres
        cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1, shift=4)
    return m


def foreground(rgb: np.ndarray, like: float = 14, shadows: bool = False) -> np.ndarray:
    """The largest thing in the photo that the background at its border doesn't reach. shadows: a darker shade
    of the background is background too."""
    lab = _lab(rgb) * (np.float32([0.2, 1, 1]) if shadows else 1)
    edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    back = (np.linalg.norm(lab - np.median(edge, 0), axis=-1) < like).astype(np.uint8)
    _, area = cv2.connectedComponents(back, connectivity=4)
    outer = np.unique(np.concatenate([area[0], area[-1], area[:, 0], area[:, -1]]))
    m = (~np.isin(area, outer[outer > 0])).astype(np.uint8)
    n, area, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros_like(m)
    return (area == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)


def start(w: int, h: int) -> dict:
    """A head in the middle of the photo, to put in place by hand."""
    return {"x": 0.5, "y": 0.5, "size": 0.85 * min(w, h) / max(w, h) / 29, "tilt": 15.0, "lean": 0.0, "turn": 0.0, "depth": 0.003}


def checked(pose: dict) -> dict:
    """A pose from the page, its numbers within what can be drawn."""
    limits = {"x": (-1, 2), "y": (-1, 2), "size": (0.002, 0.3), "tilt": (-80, 80), "lean": (-180, 180), "turn": (-180, 180), "depth": (0, 0.02)}
    out = {k: float(pose[k]) for k in limits}
    if not np.isfinite(list(out.values())).all():
        raise ValueError("The head's place isn't a number")
    return {k: float(np.clip(v, *limits[k])) for k, v in out.items()}


def find(rgb: np.ndarray) -> tuple[dict, float]:
    """(the pose whose outline fits the head in the photo, turn not looked for; how much of the head's area the
    two outlines differ by). Over FOUND the head was not found."""
    h, w = rgb.shape[:2]
    k = min(1, 640 / max(w, h))
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    best, seen = (start(w, h), 1.0), []
    # a white head on white needs a sharp eye for the background, one with a soft shadow a blunt one
    for like, shadows in ((14, 0), (7, 0), (24, 0), (4, 0), (36, 0), (14, 1), (24, 1)):
        m = foreground(small, like, bool(shadows))
        if not 0.05 < m.mean() < 0.9 or any((m != o).mean() < 0.002 for o in seen):
            continue
        seen.append(m)
        got = _fit(m, w, h)
        if got[1] < best[1]:
            best = got
        if best[1] < 0.03:
            break
    return best


FOUND = 0.06


def _fit(mask: np.ndarray, w: int, h: int) -> tuple[dict, float]:
    from scipy.optimize import minimize
    small = 160 / max(w, h)
    W, H = max(1, round(w * small)), max(1, round(h * small))
    m = cv2.resize(mask * 255, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    ys, xs = np.nonzero(m > 0.5)
    if len(xs) < 100:
        return start(w, h), 1.0
    long = max(W, H)

    def pose(q):
        return {"x": q[0] / W, "y": q[1] / H, "size": q[2] / 26 / long, "tilt": q[3] * 5, "lean": q[4] * 3, "turn": 0.0, "depth": q[5] * 0.002}

    def off(q):
        if not (0 <= q[5] <= 5 and abs(q[3]) < 13 and abs(q[4]) < 12 and q[2] > 5 and 0 <= q[6] <= 2):
            return 9.0
        return float(np.abs(cv2.GaussianBlur(silhouette(pose(q), W, H, q[6]).astype(np.float32), (3, 3), 0) - m).sum() / m.sum())
    best = (9.0, None, 9.0)
    for tilt in (-10, 5, 22):
        q = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, xs.max() - xs.min(), tilt / 5, 0, 1.5, 0.5])
        for step, n in ((1.0, 180), (0.3, 120)):
            simplex = np.r_[[q], q + step * np.diag([2, 2, 2, 1.5, 1, 1.0, 0.7])]
            r = minimize(off, q, method="Nelder-Mead", options={"initial_simplex": simplex, "maxfev": n})
            q = r.x
        # seen from below and from above, the outlines are nearly the same; heads are photographed from above
        cost = r.fun + (0.004 if q[3] < 0 else 0)
        if cost < best[0]:
            best = (cost, q, r.fun)
    return {k: round(float(v), 6) for k, v in pose(best[1]).items()}, float(best[2])


def _spots(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(position, outward normal) on the head of points of LEGO's texture (512 px)."""
    m = surfaces.LEGO_HEAD
    a, y = (u - m.cu) / (m.su * surfaces.HEAD_R), np.clip((v - m.cv) / m.sv, 0, 21)
    r = np.interp(y, [p[1] for p in PROFILE], [p[0] for p in PROFILE])
    rim = np.where(y < 4, -np.arcsin(np.clip((4 - y) / 4, 0, 1)), np.where(y > 17, np.arcsin(np.clip((y - 17) / 4, 0, 1)), 0))
    n = np.stack([np.cos(rim) * np.sin(a), np.sin(rim), -np.cos(rim) * np.cos(a)], -1)
    return np.stack([r * np.sin(a), y, -r * np.cos(a)], -1), n


def _look(rgb: np.ndarray, pose: dict, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the photo's colour at those texture points, the cosine of the angle each is seen at)."""
    h, w = rgb.shape[:2]
    p, n = _spots(u, v)
    at, c = project(p.reshape(-1, 3), pose, w, h)
    eye = np.array([0, 0, -1 / max(pose["depth"], 1e-6)]) - c
    n = n.reshape(-1, 3) @ rotation(pose).T
    square = (n * eye).sum(1) / np.linalg.norm(eye, axis=1)
    at = (at - 0.5).reshape(*u.shape, 2).astype(np.float32)
    out = cv2.remap(rgb, at[..., 0], at[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    inside = (at[..., 0] > 0) & (at[..., 0] < w - 1) & (at[..., 1] > 0) & (at[..., 1] < h - 1)
    return out, np.where(inside, square.reshape(u.shape), -1)


DEGREE = surfaces.LEGO_HEAD.su * surfaces.HEAD_R * np.pi / 180   # texture px (of 512) round the head per degree


def _strip(rgb: np.ndarray, pose: dict) -> tuple[np.ndarray, np.ndarray]:
    """What shows of the head all the way round, one column a degree from -180 to 179: (its lightness without
    slow changes such as shading, what of it is seen well)."""
    u, v = np.meshgrid(surfaces.LEGO_HEAD.cu + DEGREE * np.arange(-180, 180), np.arange(100, 400, 3.0))
    img, square = _look(rgb, {**pose, "turn": 0.0}, u, v)
    light = _lab(img)[..., 0]
    seen = square > 0.35
    k = seen.astype(np.float32)
    slow = cv2.GaussianBlur(light * k, (0, 0), 12) / np.maximum(cv2.GaussianBlur(k, (0, 0), 12), 1e-3)
    return cv2.GaussianBlur((light - slow) * k, (0, 0), 1.0), seen


def _alike(a, b, ka, kb) -> float:
    """Correlation where both are seen, less for a small shared part."""
    k = ka & kb
    if k.sum() < 0.06 * k.size:
        return -1.0
    x, y = a[k], b[k]
    all_ = np.sqrt((a[ka] ** 2).sum() * (b[kb] ** 2).sum())   # print outside the shared part counts against it
    return float((x * y).sum() / max(1e-6, np.sqrt((x * x).sum() * (y * y).sum()) * 0.5 + 0.5 * all_))


def guess_turn(rgb: np.ndarray, pose: dict) -> float:
    """How far the head is turned, by where its print is most alike left and right."""
    a, seen = _strip(rgb, pose)
    best = (-2.0, 0)
    for t in range(-60, 61):
        # the front's middle shows at column 180 + t; mirror about it
        i = 2 * (180 + t) - np.arange(360)
        ok = (i >= 0) & (i < 360)
        i = i.clip(0, 359)
        best = max(best, (_alike(a, a[:, i], seen, seen[:, i] & ok) - 0.001 * abs(t), t))
    return float(best[1])


def match_turn(rgb: np.ndarray, pose: dict, other: np.ndarray, other_pose: dict) -> float:
    """The turn that puts this photo's print where another photo's is."""
    (a, ka), (b, kb) = _strip(rgb, pose), _strip(other, other_pose)
    best = (-2.0, 0)
    for d in range(-120, 121):
        best = max(best, (_alike(np.roll(a, -d, 1), b, np.roll(ka, -d, 1), kb), d))
    return float(np.clip(other_pose["turn"] + best[1], -180, 180))


def match(rgb: np.ndarray, pose: dict, others: list[tuple[np.ndarray, dict]]) -> dict:
    """The pose put right by the other photos of the same head: turned to where their print is, then nudged so
    it lies on the one it fits best, where both see the head."""
    own = guess_turn(rgb, pose)
    others = sorted(others, key=lambda o: abs(o[1]["turn"] - own))[:3]   # those that show the same side
    tries = [_nudge(rgb, {**pose, "turn": t}, o, p) for o, p in others for t in {own, match_turn(rgb, pose, o, p)}]
    return min(tries, key=lambda t: t[0])[1]


def _nudge(rgb: np.ndarray, pose: dict, other: np.ndarray, other_pose: dict) -> tuple[float, dict]:
    from scipy.optimize import minimize
    v, u = np.mgrid[100:400:4, 0:512:4] + 0.5

    def print_of(img, p):
        look, square = _look(img, p, u, v)
        light = _lab(look)[..., 0]
        k = (square > 0.35).astype(np.float32)
        slow = cv2.GaussianBlur(light * k, (0, 0), 9) / np.maximum(cv2.GaussianBlur(k, (0, 0), 9), 1e-3)
        return cv2.GaussianBlur((light - slow) * k, (0, 0), 1.2), k > 0
    want, seen = print_of(other, other_pose)
    steps = {"turn": 3.0, "tilt": 3.0, "lean": 1.5, "y": 0.01, "size": 0.02 * pose["size"]}

    def moved(q):
        return {**pose, **{k: pose[k] + float(d) * s for (k, s), d in zip(steps.items(), q)}}

    def off(q):
        got, k = print_of(rgb, moved(q))
        return -_alike(got, want, k, seen) + 0.01 * float(q @ q)
    r = minimize(off, np.zeros(5), method="Nelder-Mead",
                 options={"initial_simplex": np.r_[np.zeros((1, 5)), np.eye(5)], "maxfev": 160})
    return float(r.fun), {k: round(v, 6) for k, v in moved(r.x).items()}


def _extend(img: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """What isn't seen in the colour of the nearest seen spot of its row (hair and stripes go on round the
    head), or of the nearest row that has one."""
    out, rows = img.copy(), np.flatnonzero(seen.sum(1) > 0.2 * img.shape[1])
    if not len(rows):
        return out
    cols = np.arange(img.shape[1])
    for y in rows:
        x = np.flatnonzero(seen[y])
        i = np.searchsorted(x, cols).clip(1, len(x) - 1) if len(x) > 1 else np.zeros(len(cols), int)
        near = np.where(np.abs(cols - x[i - 1]) <= np.abs(x[i] - cols), x[i - 1], x[i]) if len(x) > 1 else x[i]
        # from a little inside the edge, where the background doesn't shine through
        inside = np.clip(near + np.sign(near - cols) * (len(cols) // 80), 0, len(cols) - 1)
        near = np.where(seen[y][inside], inside, near)
        out[y] = np.where(seen[y][:, None], img[y], img[y, near])
    ys = np.arange(img.shape[0])
    near = rows[np.abs(ys[:, None] - rows[None]).argmin(1)]
    return out[near]


def _relight(img: np.ndarray, first: np.ndarray, both: np.ndarray) -> np.ndarray:
    """The picture in the first one's light: the mix of its channels that comes nearest where both show the
    head. A gain per channel alone would turn one plastic right and another colour wrong."""
    if both.mean() < 0.02:
        return img.astype(np.float32)
    a, b = (cv2.GaussianBlur(p, (0, 0), max(1, len(p) / 200)).astype(np.float64)[both][::7] / 255 for p in (img, first))
    A = np.c_[a, np.ones(len(a))]
    keep = 0.01 * len(a) * np.diag([1, 1, 1, 1.0])   # leans to leaving it as it is
    M = np.linalg.solve(A.T @ A + keep, A.T @ b + keep @ np.r_[np.eye(3), np.zeros((1, 3))])
    out = img.reshape(-1, 3).astype(np.float64) / 255
    return ((np.c_[out, np.ones(len(out))] @ M).clip(0, 1) * 255).reshape(img.shape).astype(np.float32)


def join(photos: list[tuple[np.ndarray, dict]], mirror: bool = False, size: int = SIZE) -> tuple[np.ndarray, float]:
    """(the head's front as LEGO's texture has it, the share of it no photo shows). The photo
    most from the front is used wherever it sees the head well, the others where they see it better, in its light. mirror: what no photo shows is taken from
    the other half of the face where that is seen, else the nearest seen colour goes on."""
    v, u = np.mgrid[:size, :size] * (512 / size) + 256 / size
    photos = sorted(photos, key=lambda p: abs(p[1]["turn"]))
    looks = [_look(rgb, pose, u, v) for rgb, pose in photos]
    first, square0 = looks[0]
    pics = [first.astype(np.float32)]
    for img, square in looks[1:]:
        both = (square > 0.45) & (square0 > 0.45)
        pics.append(_relight(img, first, both))
    squares = np.stack([s for _, s in looks])
    # prints of two photos never match to the pixel, so a wide blend would show double
    rank = squares + np.where(np.arange(len(looks))[:, None, None] == 0, np.clip((squares - 0.35) * 6, 0, 1), 0)
    k = np.exp(40 * (rank - rank.max(0)))
    k /= k.sum(0)
    out = sum(p * a[..., None] for p, a in zip(pics, k)).clip(0, 255).astype(np.uint8)
    m = surfaces.LEGO_HEAD
    # the rim below curves away from the camera and mirrors the table, so it has to be seen better
    seen = squares.max(0) > np.where(v > m.cv + 16.3 * m.sv, 0.5, SQUARE)
    head = (v[:, 0] > m.cv) & (v[:, 0] < m.cv + 21 * m.sv)   # the rows on the head
    face = (v[:, 0] > m.cv + 3 * m.sv) & (v[:, 0] < m.cv + 18 * m.sv)
    unseen = 1 - float(seen[face].mean())
    seen &= head[:, None]
    if mirror:
        there = ~seen & seen[:, ::-1]
        out[there] = out[:, ::-1][there]
        seen |= there
    return _extend(out, seen), unseen


def guide(pose: dict, w: int, h: int) -> dict:
    """What the dialog draws over the photo, as shares of its width and height: the head's rings and the
    middle of its front, each as points with whether they face the camera."""
    def line(p, n):
        at, c = project(p, pose, w, h)
        eye = np.array([0, 0, -1 / max(pose["depth"], 1e-6)]) - c
        shows = ((n @ rotation(pose).T) * eye).sum(1) > 0
        return [[round(float(x / w), 4), round(float(y / h), 4), int(s)] for (x, y), s in zip(at, shows)]
    out = np.array([1.0, 0, 1.0])
    ring = [line(p, p * out) for p in (np.r_[q, q[:1]] for q in (_ring(6.4, -4.25), _ring(13.1, 4), _ring(13.1, 17.4), _ring(8.2, 24.2)))]
    y = np.linspace(4, 17.4, 12)
    mid = np.c_[np.zeros(12), y, np.full(12, -13.1)]
    outline, _ = cv2.findContours(silhouette(pose, w, h), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge = max(outline, key=cv2.contourArea)[:, 0] if outline else np.zeros((0, 2))
    return {"rings": ring, "middle": line(mid, mid * out), "outline": [[round(float((x + 0.5) / w), 4), round(float((y + 0.5) / h), 4)] for x, y in edge]}
