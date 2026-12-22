"""Parts with one flat face that takes a print, for prints made from photos (photo.py).

LEGO's own textures say where they go on a part; a photo has only the face it shows. data/flat_parts.json
lists each part's print face, found from the LDraw library by bench/make_flat_parts.py: `origin`, `u` and `v`
(LDU) span the face's rectangle, from the print's top left corner to its right and down. `ensure` cuts that
face out of the user's own library (partcut) and registers the part as autoparts does its fits.

A photo's part is a design of its own ("photo-3754"), under a part name of its own too, so 3754 keeps LEGO's
own mapping for LEGO's textures. The tiles of batch.TILES are not in the list: the app has them already.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache

import numpy as np

from . import autoparts, lego_parts
from .lego_parts import PartSpec

DATA = os.path.join(os.path.dirname(__file__), "data", "flat_parts.json")
PREFIX = "photo-"
NEAR = 0.6      # LDU from the face's plane a triangle may be and still be the face
AGREE = 0.9995  # cosine between their normals, at least


@lru_cache(maxsize=1)
def parts() -> dict[str, dict]:
    with open(DATA, encoding="utf-8") as f:
        return {p["part"]: p for p in json.load(f)}


def real(part: str | None) -> str | None:
    """The LDraw part behind a photo's part name; any other name as it is."""
    return part[len(PREFIX):] if part and part.startswith(PREFIX) else part


def match(*numbers: str) -> str | None:
    """The design ("photo-3754", or a tile's of batch.TILES) of the first of these part numbers that has a
    flat print face, else of a variant of one (3068 or 3068a: 3068b), the most printed first."""
    from .batch import TILES
    known = {t[0]: d for d, t in TILES.items()} | {p: PREFIX + p for p in parts()}
    for n in numbers:
        if n in known:
            return known[n]
    for n in numbers:
        stem = re.fullmatch(r"(\w*\d)[a-z]?", n or "")
        hit = next((p for p in known if stem and re.fullmatch(re.escape(stem[1]) + "[a-z]?", p)), None)
        if hit:
            return known[hit]
    return None


def axes(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(right, down) of a print on a face with the outward normal n, as someone facing it reads it: the
    top of a tile from its front (-Z), a wall upright, a slope with its low edge down."""
    down = np.array([0, 0, -1.0]) if n[1] < -0.95 else np.array([0, 0, 1.0]) if n[1] > 0.95 else np.array([0, 1.0, 0])
    down = down - n * (down @ n)
    down /= np.linalg.norm(down)
    return np.cross(n, down), down


def on_face(tris: np.ndarray, n: np.ndarray, off: float) -> np.ndarray:
    """Which triangles (k, 3, 3; counter-clockwise) lie on the plane p @ n = off, facing n."""
    m = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    size = np.linalg.norm(m, axis=1)
    return (size > 1e-6) & (m @ n > AGREE * size) & (np.abs(tris @ n - off).max(1) < NEAR)


def cut_face(part: str, face: str, n: np.ndarray, off: float):
    """partcut.Cut of the part, its triangles on that plane as `face`."""
    from .partcut import cut_part
    return cut_part(part + ".dat", lambda t: face if on_face(np.asarray(t, float)[None], n, off)[0] else None, faces=(face,))


def cut(p: dict) -> tuple[PartSpec, dict]:
    o, u, v = (np.array(p[k], float) for k in ("origin", "u", "v"))
    n = np.cross(v, u)
    n /= np.linalg.norm(n)
    face = p["face"]
    got = cut_face(p["part"], face, n, float(o @ n))
    tris = got.tris.get(face, [])
    if not tris:
        raise ValueError(f"{p['part']}.dat in your LDraw library has no flat face where the print goes")
    # the rectangle as two triangles, with texture positions counted from the bottom, as LEGO's are
    rect = np.array([[o, o + v, o + u + v], [o, o + u + v, o + u]])
    uv = np.array([[[0, 1], [0, 0], [1, 0]], [[0, 1], [1, 0], [1, 1]]], float)
    good, px, fill = lego_parts._vertex_cells(tris, rect, uv)
    kind = "photo" + "".join(c for c in p["part"].lower() if c.isalnum())
    spec = PartSpec(PREFIX + p["part"], kind, PREFIX + p["part"], p["title"], ((face, "photo"),))
    entry = {"design": spec.design, "kind": kind, "title": p["title"], "residual": 0.0, "common": got.common, "photo": True,
             "faces": {face: {"obj": "photo", "cells": lego_parts._merge_cells(good, px), "plain": got.plain.get(face, []),
                              "fill": fill, "triangles": len(tris), "coverage": 1.0,
                              **({"with_print": got.with_print[face]} if got.with_print.get(face) else {})}}}
    return spec, entry


def _used_path() -> str:
    # a folder of its own: every .json beside the fits is read as one (plain_part.parts)
    return os.path.join(autoparts.cache_dir(), "photo", "parts.json")


def _used() -> list[str]:
    try:
        with open(_used_path(), encoding="utf-8") as f:
            return [p for p in json.load(f) if p in parts()]
    except (OSError, ValueError):
        return []


def ensure(part: str) -> PartSpec:
    """The part ready to print on, remembered so it is there the next time the app starts."""
    if part not in parts():
        raise ValueError(f"{part} is not in the list of parts with a flat print face")
    design = PREFIX + part
    if design not in lego_parts.BY_DESIGN:
        autoparts.register(*cut(parts()[part]))
    used = _used()
    if part not in used:
        os.makedirs(os.path.dirname(_used_path()), exist_ok=True)
        with open(_used_path(), "w", encoding="utf-8") as f:
            json.dump(used + [part], f)
    return lego_parts.BY_DESIGN[design]


def load_used() -> None:
    """The parts used before, for the projects and prints saved with them."""
    for part in _used():
        try:
            autoparts.register(*cut(parts()[part]))
        except Exception as e:  # noqa: BLE001 - one part gone from the library should not stop the app
            print(f"photo part {part}: {type(e).__name__}: {e}", flush=True)
