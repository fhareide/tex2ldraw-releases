"""How lego.py and the lego-bridge program talk: one JSON value a line, over its stdin and stdout.

    -> {"id": 1, "method": "brick", "args": {"design": "3005", "revision": "L", "path": "..."}}
    <- {"id": 1, "result": ...}      or {"id": 1, "error": {"type": "LookupError", "message": "..."}}
    <- {"id": 1, "event": "step", "args": [0, 12, "10270"]}    while it works (crawl)
    -> {"cancel": 1}                                           stop it when it next looks

Requests run side by side and are answered as each is done. The program ends when its stdin does.
The first request is "hello", answered {"protocol": PROTOCOL}. Methods and arguments are lego.py's
functions. Meshes are plain lists of numbers and pictures base64, for programs in any language.
"""
from __future__ import annotations

import base64
import urllib.error
import xml.etree.ElementTree as ET

import numpy as np

from .lego_model import Brick, Mesh, SheetBundle, Sticker, StickerPlacement, StickerSheet, pack, unpack

PROTOCOL = 1  # bumped when either side would misread the other


def _b64(data: bytes | None) -> str | None:
    return None if data is None else base64.b64encode(data).decode("ascii")


def _bytes(text: str | None) -> bytes | None:
    return None if text is None else base64.b64decode(text)


def _mesh(m: Mesh) -> dict:
    return {"name": m.name, "v": m.v.tolist(), "vt": m.vt.tolist(), "f": m.f.tolist(),
            "vt1": None if m.vt1 is None else m.vt1.tolist()}


def _to_mesh(d: dict) -> Mesh:
    return Mesh(d["name"], np.array(d["v"], float).reshape(-1, 3), np.array(d["vt"], float).reshape(-1, 2),
                np.array(d["f"], int).reshape(-1, 3),
                None if d["vt1"] is None else np.array(d["vt1"], float).reshape(-1, 2))


def _brick(b: Brick | None) -> dict | None:
    return b and {"design": b.design, "revision": b.revision, "meshes": [_mesh(m) for m in b.meshes], "xml": b.xml,
                  "partinfo": b.partinfo, "shell_png": _b64(b.shell_png)}


def _to_brick(d: dict | None) -> Brick | None:
    return d and Brick(d["design"], d["revision"], [_to_mesh(m) for m in d["meshes"]], d["xml"], d["partinfo"],
                       _bytes(d["shell_png"]))


def _sheet(s: StickerSheet) -> dict:
    return {**vars(s), "stickers": [{**vars(x), "placements": [vars(p) for p in x.placements]} for x in s.stickers]}


def _to_sheet(d: dict) -> StickerSheet:
    return StickerSheet(**{**d, "instructions": [tuple(x) for x in d["instructions"]], "stickers": [
        Sticker(**{**x, "placements": [StickerPlacement(**p) for p in x["placements"]]}) for x in d["stickers"]]})


def _bundle(b: SheetBundle) -> dict:
    return {"textures": {k: _b64(v) for k, v in b.textures.items()}, "shapes": {k: _mesh(m) for k, m in b.shapes.items()},
            "placed": {k: _mesh(m) for k, m in b.placed.items()}, "rotations": b.rotations}


def _to_bundle(d: dict) -> SheetBundle:
    return SheetBundle({k: _bytes(v) for k, v in d["textures"].items()}, {k: _to_mesh(m) for k, m in d["shapes"].items()},
                       {k: _to_mesh(m) for k, m in d["placed"].items()}, {int(k): v for k, v in d["rotations"].items()})


# method -> (its answer as JSON, and back); the others' answers are JSON as they are
_ANSWERS = {
    "model": (list, tuple),
    "elements": (lambda r: [pack(e) for e in r], lambda r: [unpack(e) for e in r]),
    "stickers": (lambda r: [_sheet(s) for s in r], lambda r: [_to_sheet(s) for s in r]),
    "texture_designs": (list, lambda r: [tuple(x) for x in r]),
    "brick": (_brick, _to_brick),
    "decoration": (lambda r: {k: _b64(v) for k, v in r.items()}, lambda r: {k: _bytes(v) for k, v in r.items()}),
    "sheet_ref": (list, tuple),
    "sticker_sheet": (_bundle, _to_bundle),
}


def encode(method: str, answer):
    return _ANSWERS[method][0](answer) if method in _ANSWERS else answer


def decode(method: str, data):
    return _ANSWERS[method][1](data) if method in _ANSWERS else data


# -- errors: raised again on the other side as what callers there catch ----
_ERRORS = {e.__name__: e for e in (LookupError, KeyError, IndexError, ValueError, TypeError, OSError, FileNotFoundError,
                                   PermissionError, TimeoutError, ConnectionError, ConnectionResetError,
                                   ConnectionRefusedError, RuntimeError)}


def encode_error(e: BaseException) -> dict:
    if isinstance(e, urllib.error.HTTPError):
        return {"type": "HTTPError", "message": e.msg, "code": e.code, "url": e.url}
    if isinstance(e, urllib.error.URLError):
        return {"type": "URLError", "message": str(e.reason)}
    if isinstance(e, ET.ParseError):
        return {"type": "ParseError", "message": str(e)}
    name = next((c.__name__ for c in type(e).__mro__ if _ERRORS.get(c.__name__) is c), None)
    if name is None:
        return {"type": "RuntimeError", "message": f"{type(e).__name__}: {e}"}
    return {"type": name, "message": str(e.args[0]) if name == "KeyError" and e.args else str(e)}


def decode_error(d: dict) -> Exception:
    kind, message = d.get("type"), d.get("message", "")
    if kind == "HTTPError":
        return urllib.error.HTTPError(d.get("url", ""), d.get("code", 0), message, None, None)
    if kind == "URLError":
        return urllib.error.URLError(message)
    if kind == "ParseError":
        return ET.ParseError(message)
    return _ERRORS.get(kind, RuntimeError)(message)
