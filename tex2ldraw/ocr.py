"""Text detection and recognition: PP-OCRv4 (via RapidOCR's ONNX export) on onnxruntime.

Only the two networks are used, with the pre- and post-processing RapidOCR does around them
(DB text boxes, CTC decoding), so nothing beyond onnxruntime, OpenCV and shapely is needed;
the rapidocr package itself would pull in the full opencv-python next to our headless one.

The models come from the rapidocr_onnxruntime wheel on PyPI (Apache-2.0), downloaded once
into the settings folder (models/) and checked against its SHA-256, as upscale.py does.
Upright text only: no angle classifier.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import threading
import urllib.request
import zipfile

import cv2
import numpy as np
from shapely.geometry import Polygon

from .config import config_path

WHEEL = "rapidocr_onnxruntime-1.4.4-py3-none-any.whl"
URL = ("https://files.pythonhosted.org/packages/ba/12/1e5497183bdbe782dbb91bad1d0d2297dba4d2831b2652657f7517bfc6df/"
       + WHEEL)
WHEEL_SHA256 = "971d7d5f223a7a808662229df1ef69893809d8457d834e6373d3854bc1782cbf"
MODELS = {"ch_PP-OCRv4_det_infer.onnx": "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
          "ch_PP-OCRv4_rec_infer.onnx": "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"}
DET, REC = MODELS

# RapidOCR's defaults (config.yaml)
DET_SIDE = 736             # the short side is scaled up to at least this
DET_THRESH, BOX_THRESH, UNCLIP = 0.3, 0.5, 1.6
REC_H, REC_W = 48, 320
TEXT_SCORE = 0.5

_lock = threading.Lock()
_sessions: dict | None = None


def models_dir() -> str:
    return os.path.join(os.path.dirname(config_path()), "models")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fetch() -> None:
    """The two models into models_dir(), from the wheel, each checked."""
    os.makedirs(models_dir(), exist_ok=True)
    with urllib.request.urlopen(URL) as r:
        data = r.read()
    if _sha(data) != WHEEL_SHA256:
        raise ValueError(f"Text recognition: {WHEEL} from {URL} has the wrong checksum")
    z = zipfile.ZipFile(io.BytesIO(data))
    for name, sha in MODELS.items():
        b = z.read("rapidocr_onnxruntime/models/" + name)
        if _sha(b) != sha:
            raise ValueError(f"Text recognition: {name} in {WHEEL} has the wrong checksum")
        path = os.path.join(models_dir(), name)
        with open(path + ".part", "wb") as f:
            f.write(b)
        os.replace(path + ".part", path)


def _load() -> dict:
    global _sessions
    with _lock:
        if _sessions is None:
            try:
                import onnxruntime as ort
            except ImportError as e:
                raise RuntimeError("Text recognition needs onnxruntime: run.bat --update (or pip install onnxruntime)") from e
            if not all(os.path.exists(os.path.join(models_dir(), n)) for n in MODELS):
                _fetch()
            so = ort.SessionOptions()
            so.log_severity_level = 3
            mk = lambda n: ort.InferenceSession(os.path.join(models_dir(), n), so, providers=["CPUExecutionProvider"])
            rec = mk(REC)
            chars = rec.get_modelmeta().custom_metadata_map["character"].splitlines()
            _sessions = {"det": mk(DET), "rec": rec, "chars": ["blank"] + chars + [" "]}
        return _sessions


def _boxes(det, bgr: np.ndarray) -> list[np.ndarray]:
    """DB text boxes, (4, 2) float corners tl, tr, br, bl in image px."""
    h, w = bgr.shape[:2]
    r = DET_SIDE / min(h, w) if min(h, w) < DET_SIDE else 1.0
    rh, rw = max(32, int(round(h * r / 32)) * 32), max(32, int(round(w * r / 32)) * 32)
    x = (cv2.resize(bgr, (rw, rh)).astype(np.float32) / 255 - 0.5) / 0.5
    pred = det.run(None, {det.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
    mask = cv2.dilate((pred > DET_THRESH).astype(np.uint8), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours[:1000]:
        rect = cv2.minAreaRect(c)
        if min(rect[1]) < 3:
            continue
        pts = cv2.boxPoints(rect)
        m = np.zeros(mask.shape, np.uint8)
        cv2.fillPoly(m, [pts.astype(np.int32)], 1)
        if cv2.mean(pred, m)[0] < BOX_THRESH:
            continue
        p = Polygon(pts)
        grown = p.buffer(p.area * UNCLIP / p.length)  # pyclipper's round offset in RapidOCR
        rect = cv2.minAreaRect(np.asarray(grown.exterior.coords, np.float32))
        if min(rect[1]) < 5:
            continue
        b = cv2.boxPoints(rect) * [w / rw, h / rh]
        out.append(_order(np.clip(np.round(b), 0, [w, h])))
    return out


def _order(p: np.ndarray) -> np.ndarray:
    """tl, tr, br, bl"""
    xs = p[np.argsort(p[:, 0])]
    (tl, bl), (tr, br) = xs[:2][np.argsort(xs[:2, 1])], xs[2:][np.argsort(xs[2:, 1])]
    return np.array([tl, tr, br, bl], np.float32)


def _crop(bgr: np.ndarray, b: np.ndarray) -> np.ndarray:
    w = int(max(np.linalg.norm(b[0] - b[1]), np.linalg.norm(b[2] - b[3])))
    h = int(max(np.linalg.norm(b[0] - b[3]), np.linalg.norm(b[1] - b[2])))
    M = cv2.getPerspectiveTransform(b, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    img = cv2.warpPerspective(bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.rot90(img) if h / max(w, 1) >= 1.5 else img


def _read(rec, chars: list[str], crop: np.ndarray) -> tuple[str, float]:
    h, w = crop.shape[:2]
    W = max(REC_W, int(REC_H * w / h))
    rw = min(W, int(math.ceil(REC_H * w / h)))
    x = np.zeros((3, REC_H, W), np.float32)
    x[:, :, :rw] = ((cv2.resize(crop, (rw, REC_H)).astype(np.float32) / 255 - 0.5) / 0.5).transpose(2, 0, 1)
    pred = rec.run(None, {rec.get_inputs()[0].name: x[None]})[0][0]
    idx, prob = pred.argmax(1), pred.max(1)
    keep = np.r_[True, idx[1:] != idx[:-1]] & (idx != 0)
    text = "".join(chars[i] for i in idx[keep])
    return text, float(prob[keep].mean()) if keep.any() else 0.0


def read(rgb: np.ndarray) -> list[tuple[np.ndarray, str, float]]:
    """(corners tl, tr, br, bl in px, text, score) per line of text found in an RGB image, top to bottom."""
    s = _load()
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    found = []
    for b in sorted(_boxes(s["det"], bgr), key=lambda b: (b[0, 1], b[0, 0])):
        text, score = _read(s["rec"], s["chars"], _crop(bgr, b))
        if text.strip() and score >= TEXT_SCORE:
            found.append((b, text.strip(), score))
    return found
