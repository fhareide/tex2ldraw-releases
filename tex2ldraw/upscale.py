"""Learned upscale (prototype): Real-ESRGAN x4plus_anime_6B, then mean-shift, before colour reduction.

Cleans halftone, JPEG noise and soft lettering in small illustrated prints (posters, comic
tiles) the way a vectoriser's learned pre-pass does. The network (RRDBNet, 6 blocks) runs
in plain numpy, so nothing beyond numpy and OpenCV is needed; it is slow (about two minutes
for a 250 x 500 px image), so each result is kept on disk by image hash.

The weights are the official release file, downloaded once into the settings folder
(models/) and checked against its SHA-256. They are read with a restricted unpickler that
only rebuilds float tensors and dicts, so the file cannot run code.
"""
from __future__ import annotations

import collections
import hashlib
import os
import pickle
import threading
import urllib.request
import zipfile

import cv2
import numpy as np
from numpy.lib.stride_tricks import as_strided, sliding_window_view

from .config import config_path

WEIGHTS = "RealESRGAN_x4plus_anime_6B.pth"
URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/" + WEIGHTS
SHA256 = "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da"
MAX_PIXELS = 400_000  # larger sources would take many minutes in numpy
MEAN_SHIFT = (20, 28)  # spatial / colour radius on the 4x image: flattens what the network leaves

_lock = threading.Lock()
_params: dict | None = None


def models_dir() -> str:
    return os.path.join(os.path.dirname(config_path()), "models")


def _weights_path() -> str:
    path = os.path.join(models_dir(), WEIGHTS)
    if os.path.exists(path):
        return path
    os.makedirs(models_dir(), exist_ok=True)
    tmp = path + ".part"
    urllib.request.urlretrieve(URL, tmp)
    with open(tmp, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != SHA256:
        os.remove(tmp)
        raise ValueError(f"Learned upscale: {WEIGHTS} from {URL} has the wrong checksum")
    os.replace(tmp, path)
    return path


def _load(path: str) -> dict:
    z = zipfile.ZipFile(path)
    prefix = z.namelist()[0].split("/")[0]
    dtypes = {"FloatStorage": np.float32, "HalfStorage": np.float16}

    def rebuild(storage, offset, size, stride, *_):
        it = storage.itemsize
        return as_strided(storage[offset:], shape=tuple(size), strides=tuple(s * it for s in stride)).copy()

    class Safe(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return rebuild
            if module == "torch" and name in dtypes:
                return name
            raise pickle.UnpicklingError(f"refusing {module}.{name}")

        def persistent_load(self, pid):
            _, kind, key, _loc, _n = pid
            return np.frombuffer(z.read(f"{prefix}/data/{key}"), dtypes[kind])

    with z.open(f"{prefix}/data.pkl") as f:
        d = Safe(f).load()
    d = d.get("params_ema") or d.get("params") or d
    return {k: np.ascontiguousarray(v, np.float32) for k, v in d.items()}


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3x3 convolution with padding 1; x is (C, H, W)."""
    C, H, W = x.shape
    win = sliding_window_view(np.pad(x, ((0, 0), (1, 1), (1, 1))), (3, 3), axis=(1, 2))
    cols = win.transpose(1, 2, 0, 3, 4).reshape(H * W, C * 9)
    return (cols @ w.reshape(w.shape[0], -1).T + b).T.reshape(-1, H, W)


def _lrelu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, 0.2 * x)


def _rdb(x: np.ndarray, P: dict, p: str) -> np.ndarray:
    feats = [x]
    for i in range(1, 5):
        feats.append(_lrelu(_conv(np.concatenate(feats), P[f"{p}conv{i}.weight"], P[f"{p}conv{i}.bias"])))
    return _conv(np.concatenate(feats), P[p + "conv5.weight"], P[p + "conv5.bias"]) * 0.2 + x


def _net(img: np.ndarray, P: dict, n_blocks: int) -> np.ndarray:
    """(3, H, W) RGB in 0..1 -> (3, 4H, 4W)."""
    c = lambda x, n: _conv(x, P[n + ".weight"], P[n + ".bias"])
    feat = c(img, "conv_first")
    body = feat
    for i in range(n_blocks):
        out = body
        for r in ("rdb1", "rdb2", "rdb3"):
            out = _rdb(out, P, f"body.{i}.{r}.")
        body = out * 0.2 + body
    feat = feat + c(body, "conv_body")
    for n in ("conv_up1", "conv_up2"):
        feat = _lrelu(c(feat.repeat(2, 1).repeat(2, 2), n))
    return c(_lrelu(c(feat, "conv_hr")), "conv_last")


def _esrgan(rgb: np.ndarray, P: dict, tile: int = 64, pad: int = 12) -> np.ndarray:
    n_blocks = 1 + max(int(k.split(".")[1]) for k in P if k.startswith("body."))
    x = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    _, H, W = x.shape
    out = np.zeros((3, 4 * H, 4 * W), np.float32)
    for y in range(0, H, tile):  # tiles overlap by pad px so their seams don't show
        for xx in range(0, W, tile):
            y0, x0 = max(y - pad, 0), max(xx - pad, 0)
            y1, x1 = min(y + tile + pad, H), min(xx + tile + pad, W)
            o = _net(np.ascontiguousarray(x[:, y0:y1, x0:x1]), P, n_blocks)
            th, tw = 4 * (min(y + tile, H) - y), 4 * (min(xx + tile, W) - xx)
            out[:, 4 * y:4 * y + th, 4 * xx:4 * xx + tw] = o[:, 4 * (y - y0):4 * (y - y0) + th, 4 * (xx - x0):4 * (xx - x0) + tw]
    return (np.clip(out, 0, 1).transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)


def clean(rgb: np.ndarray, flatten: float | None = None) -> np.ndarray:
    """The image 4x larger, cleaned: Real-ESRGAN anime, then mean-shift (colour radius `flatten`,
    MEAN_SHIFT's when None, none at 0). RGB uint8 in and out. The network's own output is kept
    on disk, so another `flatten` is quick."""
    global _params
    h, w = rgb.shape[:2]
    if h * w > MAX_PIXELS:
        raise ValueError(f"Learned upscale is a prototype for small prints: {w} x {h} px is over "
                         f"{MAX_PIXELS:,} px (it would take many minutes). Turn it off for this image.")
    rgb = np.ascontiguousarray(rgb[..., :3], np.uint8)
    flatten = MEAN_SHIFT[1] if flatten is None else float(flatten)

    def kept(name):
        path = os.path.join(models_dir(), "cache", name + ".png")
        img = cv2.imread(path, cv2.IMREAD_COLOR) if os.path.exists(path) else None
        return path, img if img is not None and img.shape[:2] == (4 * h, 4 * w) else None
    data = rgb.tobytes() + repr(rgb.shape).encode()
    if flatten == MEAN_SHIFT[1]:  # as it was kept before the network's output was kept on its own
        _, img = kept(hashlib.blake2b(data + repr(MEAN_SHIFT).encode(), digest_size=16).hexdigest())
        if img is not None:
            return img[..., ::-1].copy()
    raw, bgr = kept("net-" + hashlib.blake2b(data, digest_size=16).hexdigest())
    if bgr is None:
        with _lock:
            if _params is None:
                _params = _load(_weights_path())
            bgr = _esrgan(rgb, _params)[..., ::-1].copy()
        os.makedirs(os.path.dirname(raw), exist_ok=True)
        cv2.imwrite(raw, bgr)
    if flatten > 0:
        bgr = cv2.pyrMeanShiftFiltering(bgr, MEAN_SHIFT[0], flatten, maxLevel=1)
    return bgr[..., ::-1].copy()


# --- Fast: a sharp resize, flattened the way the learned one is ----------------------------------

MODES = ("", "fast", "learned")  # Options.upscale: off, the fast upscale, the learned upscaler
FAST_MAX = 2048        # px: the fast upscale's largest side (a big texture gets less than 4x)
FAST_SHARPEN = 1.5     # unsharp mask amount, radius FAST_SHARPEN_R px (on the 4x image)
FAST_SHARPEN_R = 2.0
FAST_MEAN_SHIFT = (16, 28)  # spatial / colour radius: flattens the colours, as MEAN_SHIFT does


def spec(how) -> tuple[str, float, float]:
    """(mode, sharpen, flatten) of an Upscale setting: a mode ("fast", "learned") alone, or with
    its options after it ("fast,2,40"): sharpen, the unsharp mask's amount (Fast only), and
    flatten, the mean-shift's colour radius (0: colours left as they come). Left out or not a
    number: the mode's own."""
    name, *rest = str(how or "").split(",")
    own = (FAST_SHARPEN, float(FAST_MEAN_SHIFT[1])) if name == "fast" else (0.0, float(MEAN_SHIFT[1]))

    def num(i, hi):
        try:
            return min(max(float(rest[i]), 0.0), hi)
        except (IndexError, ValueError):
            return own[i]
    return name, (num(0, 4.0) if name == "fast" else 0.0), num(1, 80.0)


def mode(v) -> str:
    """Options.upscale from what settings hold: True (the old switch) is the learned upscaler;
    a mode with its options is written the one way ("fast,2,40"), with its own options as the
    mode alone."""
    if v is True:
        return "learned"
    name, sharpen, flatten = spec(v) if isinstance(v, str) else ("", 0.0, 0.0)
    if not name or name not in MODES:
        return ""
    return name if (sharpen, flatten) == spec(name)[1:] else f"{name},{sharpen:g},{flatten:g}"


def apply(rgb: np.ndarray, how: str) -> np.ndarray:
    """rgb (uint8) through the upscaler `how` names (spec: "fast" or "learned", with options)."""
    name, sharpen, flatten = spec(how)
    if name == "fast":
        return fast(rgb, sharpen=sharpen, flatten=flatten)
    return clean(rgb) if flatten == MEAN_SHIFT[1] else clean(rgb, flatten)


def fast(rgb: np.ndarray, factor: int = 4, sharpen: float = FAST_SHARPEN,
         flatten: float = FAST_MEAN_SHIFT[1]) -> np.ndarray:
    """The image `factor` x larger (less for a big one: FAST_MAX) in under a second: Lanczos,
    an unsharp mask (amount `sharpen`) so thin lines keep their strength, then mean-shift (colour
    radius `flatten`) to flatten the colours (learned's last step); either left out at 0. Not as
    clean as the learned upscaler on thin lines. RGB uint8."""
    rgb = np.ascontiguousarray(rgb[..., :3], np.uint8)
    h, w = rgb.shape[:2]
    f = max(1, min(int(factor), FAST_MAX // max(h, w)))
    if f == 1:
        return rgb.copy()
    up = cv2.resize(rgb, (w * f, h * f), interpolation=cv2.INTER_LANCZOS4)
    if sharpen > 0:
        soft = cv2.GaussianBlur(up, (0, 0), FAST_SHARPEN_R * f / 4)
        up = cv2.addWeighted(up, 1 + sharpen, soft, -sharpen, 0)
    if flatten > 0:
        up = cv2.pyrMeanShiftFiltering(up[..., ::-1].copy(), FAST_MEAN_SHIFT[0], flatten, maxLevel=1)[..., ::-1]
    return up.copy()


def rgba(img: np.ndarray, how: str) -> np.ndarray:
    """An RGBA print (uint8, straight alpha) larger through the upscaler `how` names: its colours
    from that (transparent pixels given the nearest opaque colour first, as palette does), its
    alpha resized smoothly."""
    from scipy import ndimage
    rgb, a = img[..., :3], img[..., 3]
    clear = a < 128
    if clear.any() and not clear.all():
        _, (iy, ix) = ndimage.distance_transform_edt(clear, return_indices=True)
        rgb = rgb[iy, ix]
    up = apply(np.ascontiguousarray(rgb), how)
    h, w = up.shape[:2]
    ua = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.dstack([up, ua])


def image(path: str, how: str) -> str:
    """The print at `path` through the upscaler `how` names, as a PNG kept on disk (by the file,
    its time and the upscaler), so the views can show what the colours are reduced from."""
    from PIL import Image
    how = mode(how) or "fast"
    st = os.stat(path)
    key = hashlib.sha1(repr((os.path.abspath(path), st.st_mtime_ns, st.st_size, how, FAST_SHARPEN,
                              FAST_SHARPEN_R, FAST_MEAN_SHIFT, MEAN_SHIFT)).encode()).hexdigest()[:20]
    out = os.path.join(models_dir(), "cache", f"view-{key}.png")
    if not os.path.exists(out):
        with Image.open(path) as im:
            big = rgba(np.asarray(im.convert("RGBA")), how)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".part.png"
        Image.fromarray(big).save(tmp)
        os.replace(tmp, out)
    return out
