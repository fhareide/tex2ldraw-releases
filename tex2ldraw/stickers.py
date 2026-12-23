"""Stickers from the Builder app's sticker sheets as LDraw sticker parts.

builder_app.import_sticker_sheet writes builder-app/stickers/<sheet element>/:
the stickers' textures (<decoration>_<n>.png, e.g. 107614_2.png) and
sheet.json with each sticker's shape (LEGO's flat mesh in LDD units, y = 0,
UVs on the texture) and every place it is stuck.

A flat sticker is written the way LDraw draws them: a 0.25 LDU thick plate in
the outline of its shape, the print on top (y = -0.25), sides and underside
colour 16, the origin where LEGO has it (the middle of the underside). The
sides and underside are LDraw's sticker back subpart where the library has one
of the shape (s/stickerback008x041.dat, `flat_back`), else drawn here. The
file is named after the sheet's element and the sticker's place on it
(sticker 2 of sheet 6480908 is 6480908b.dat), the title gives its size in
studs as LDraw does ("Sticker  0.8 x  3.0 with ..."; depth along Z first).

The shape's UVs are an affine map of its (x, z): u runs along +x and v along
-z, so the printed top is one surface cell whose outline is the shape's.

On its part: every placement in sheet.json holds R, t taking the sticker's
frame into its part's (LDD units, p @ R + t), and the part's OBJ is fitted to
the LDraw part (geomdump.part_fit), so the sticker's pose on the LDraw part
follows (`pose`). A placement LEGO bent to the part (`flat` false) is a
formed sticker, `<element><letter>c01.dat`, in the part's own frame as
LDraw's formed stickers are (`0 !HELP` names the part): on the part's LDraw
back (s/93273b01.dat, `formed_back`) when one lies where LEGO's is, the print
0.25 LDU off it with LEGO's texture positions; else LEGO's placed mesh, already
0.25 LDU off the part, is the printed top (one cell per flat stretch of it),
with a 0.25 LDU body under it. A shortcut, `<part>dNN.dat`, is the
part with every sticker stuck on one instance of it in the set's model.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from .ldraw_out import STUD, resolve_digits
from .mesh import _triangulate_polygon
from .surfaces import Cell, Surface

LDU_PER_LDD = 25.0                         # 1 LDD unit = 10 mm = 25 LDU
AXES = np.diag([1.0, -1.0, -1.0])          # LDD (x, y up, z front) -> LDraw (x, y down, z back)
THICKNESS = 0.25                           # LDU, as LDraw's stickers
TEXTURE_RE = re.compile(r"^(\d+)_(\d+)\.png$", re.I)
SHEET_FILE = "sheet.json"


@lru_cache(maxsize=64)
def _sheet(path: str, mtime: float) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_sheet(folder: str) -> dict | None:
    path = os.path.join(folder, SHEET_FILE)
    try:
        return _sheet(path, os.path.getmtime(path))
    except (OSError, ValueError):
        return None


def letters(n: int) -> str:
    """A sticker's number on its sheet as LDraw's suffix: 1 -> a, 26 -> z, 27 -> aa."""
    s = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(97 + r) + s
    return s or "a"


@dataclass
class StickerInfo:
    sheet: dict
    sticker: dict
    folder: str

    @property
    def element(self) -> str:
        return self.sheet.get("element") or self.sheet.get("sheet", "")

    @property
    def index(self) -> int:
        return int(self.sticker["index"])

    @property
    def name(self) -> str:
        """The part's file name: 6480908b.dat."""
        return f"{self.element}{letters(self.index)}.dat"

    @property
    def design(self) -> str:
        """The texture list's group for the sheet."""
        return f"sticker-{self.element}"

    def mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.sticker.get("mesh")
        if not m:
            raise ValueError(f"sticker {self.sticker.get('texture')} has no shape")
        return np.array(m["v"], float).reshape(-1, 3), np.array(m["vt"], float).reshape(-1, 2), \
            np.array(m["f"], int).reshape(-1, 3)

    def size(self) -> tuple[float, float]:
        """(x, z) extent in LDU."""
        v = self.mesh()[0]
        return tuple(float(d) * LDU_PER_LDD for d in v[:, [0, 2]].max(0) - v[:, [0, 2]].min(0))

    def title(self, what: str = "Pattern") -> str:
        """LDraw's sizes are nominal: with a back of LDraw's under it the sticker has the back's
        size (a sticker 3.7 studs long on stickerback018x038 is "1.8 x 3.8"; releases #57)."""
        x, z = (d / STUD for d in self.size())
        back = _back_size(self)
        if back:
            z, x = back if z <= x else back[::-1]
        return f"Sticker {z:4.1f} x {x:4.1f} with {what}"

    def keywords(self, rebrickable: str = "") -> list[str]:
        words = [f"Set {s}" for s in self.sheet.get("sets", [])]
        if rebrickable:
            words.append(f"Rebrickable {rebrickable}")
        return [f"0 !KEYWORDS {', '.join(words)}"] if words else []

    def placements(self) -> list[dict]:
        return self.sticker.get("placements", [])


def find(texture_path: str) -> StickerInfo | None:
    """The sticker a texture in a sheet folder is, or None for other textures."""
    name = os.path.basename(texture_path)
    if not TEXTURE_RE.match(name):
        return None
    folder = os.path.dirname(os.path.abspath(texture_path))
    sheet = load_sheet(folder)
    if not sheet:
        return None
    st = next((s for s in sheet.get("stickers", []) if s.get("texture", "").lower() == name.lower()), None)
    return StickerInfo(sheet, st, folder) if st else None


def sheet_textures(root: str) -> dict[str, StickerInfo]:
    """Texture file name -> sticker, for every sheet folder under root (builder-app/stickers)."""
    out = {}
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return out
    for d in names:
        folder = os.path.join(root, d)
        sheet = load_sheet(folder)
        for st in (sheet or {}).get("stickers", []):
            if os.path.isfile(os.path.join(folder, st.get("texture", ""))):
                out[st["texture"]] = StickerInfo(sheet, st, folder)
    return out


# -- geometry ----------------------------------------------------------------
def _back_size(info: StickerInfo) -> tuple[float, float] | None:
    """(short, long) side in studs of the flat LDraw back the sticker gets, None without one."""
    try:
        m = re.match(r"s\\stickerback(\d{3})x(\d{3})", surface(info, 256, 256).extra.get("back", ""))
    except Exception:  # noqa: BLE001 - no mesh to read a shape from: the sticker's own size
        return None
    return (int(m.group(1)) / 10, int(m.group(2)) / 10) if m else None


def _px(vt: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.c_[vt[:, 0] * w, (1 - vt[:, 1]) * h]


def _affine(px: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    A = np.c_[px, np.ones(len(px))]
    M, *_ = np.linalg.lstsq(A, xyz, rcond=None)
    return M.T


def _biggest(g):
    """A union's biggest piece (bits that only touch), simplified."""
    if g.geom_type != "Polygon":
        g = max(g.geoms, key=lambda p: p.area)
    return g.simplify(1e-6)


def surface(info: StickerInfo, w: int, h: int, backs: bool = True) -> Surface:
    """The sticker's printed top as one cell: its shape's outline in texture px, mapped to y = -0.25.
    Under it LDraw's sticker back when one has the shape (flat_back), else a body of our own."""
    v, vt, f = info.mesh()
    px = _px(vt, w, h)
    top = v @ AXES.T * LDU_PER_LDD
    top[:, 1] = -THICKNESS
    M = _affine(px, top)
    outline = _biggest(unary_union([Polygon(px[t]).buffer(0) for t in f if abs(Polygon(px[t]).area) > 1e-9]))
    ring = np.array(outline.exterior.coords[:-1])
    # faces come out with positive shoelace area in image px; mirrored maps write them reversed
    flip = np.linalg.det(M[[0, 2]][:, :2]) > 0
    s = Surface(f"sticker-{info.element}-{info.index}", [Cell(ring, M, bool(flip))], (w, h),
                mapping=f"Sticker shape {info.sticker.get('shape')}")
    A = M[[0, 2]]  # texture px -> (x, z)
    back = flat_back(Polygon(np.c_[ring, np.ones(len(ring))] @ A.T)) if backs else "sticker backs off"
    if isinstance(back, str):
        s.base_lines = base_lines(s)
        s.extra["back"] = f"no LDraw back: {back}"
        return s
    name, R, c, xz, iou = back
    # the top takes the back's outline, so the print meets its sides
    ring = (xz - A[:, 2]) @ np.linalg.inv(A[:, :2]).T
    s.cells = [Cell(ring, M, bool(flip))]
    s.base_lines = ["0 // Sticker back", ref_line(R, c, f"s\\{name}.dat")]
    s.mapping += f", on LDraw's back {name}.dat"
    s.extra["back"] = f"s\\{name}.dat (shape {iou:.0%} the same)"
    return s


# -- a sticker of your own image ---------------------------------------------------------
# A sticker you print yourself: the image is the print, and its outline (where it is cut) is
# either the print grown by a margin, or the shape of a cut line drawn in one colour (not
# printed). Under it a plate of colour 16, 0.25 or 0.5 LDU thick. The image's scale is its DPI
# (or its width in LDU). The space between the print and the edge is the image's clear part:
# part colour (16) unless that colour is changed in the colour list.
OWN_THICKNESS = (0.25, 0.5)
LDU_MM = 0.4  # one LDU is 0.4 mm


@dataclass
class OwnSticker:
    outline: str = "print"       # "print": the print grown by margin; "color": the cut line in color
    margin: float = 1.0          # LDU round the print
    color: str = "#ff00ff"       # the cut line's colour
    tolerance: int = 40          # how far (0 - 255 per channel) a pixel may be off the cut colour
    thickness: float = 0.25      # LDU
    dpi: float = 300.0           # the image's resolution as printed
    width: float = 0.0           # or its width in LDU (0: by dpi)

    @classmethod
    def from_dict(cls, d: dict | None) -> OwnSticker:
        d = d or {}

        def num(k, lo, hi):
            try:
                return min(max(float(d.get(k, getattr(cls, k))), lo), hi)
            except (TypeError, ValueError):
                return getattr(cls, k)
        t = num("thickness", 0.25, 0.5)
        return cls(outline="color" if d.get("outline") == "color" else "print", margin=num("margin", 0.0, 200.0),
                   color=str(d.get("color") or cls.color), tolerance=int(num("tolerance", 0, 255)),
                   thickness=min(OWN_THICKNESS, key=lambda x: abs(x - t)), dpi=num("dpi", 1.0, 10000.0),
                   width=num("width", 0.0, 100000.0))

    def ldu_per_px(self, w: int) -> float:
        return self.width / w if self.width > 0 else 25.4 / self.dpi / LDU_MM

    def rgb(self) -> np.ndarray:
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})", self.color.strip())
        if not m:
            raise ValueError(f"The cut colour {self.color!r} is not a colour (#RRGGBB)")
        return np.array([int(m.group(1)[i:i + 2], 16) for i in (0, 2, 4)], float)


def _mask_polygon(mask: np.ndarray):
    """The outer outlines of a pixel mask, in texture px (a pixel spans x .. x + 1), unioned.
    Vectorised as the print's own outlines are (simplify.simplify_chain): the pixels' staircase
    smoothed into lines and curves, sharp corners kept."""
    import cv2

    from .simplify import simplify_chain
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in contours:
        p = c.reshape(-1, 2).astype(float) + 0.5  # pixel centres, every one
        if len(p) >= 12:
            p = simplify_chain(np.vstack([p, p[:1]]), True, tol=0.5, corner_k=4, corner_angle=125,
                               smooth_iters=8)[:-1]
        g = Polygon(p).buffer(0) if len(p) >= 3 else Point(*p[0]).buffer(0.5)
        if not g.is_empty:
            polys.append(g.buffer(0.5, join_style=2))  # out to the pixels' own edges
    return unary_union(polys) if polys else None


def _cut_image(path: str, rgba: np.ndarray, line: np.ndarray) -> str:
    """The image with the cut line's pixels clear (not printed), kept in the temp folder."""
    import hashlib
    import tempfile

    from PIL import Image
    out = rgba.copy()
    out[line, 3] = 0
    key = hashlib.sha1(out.tobytes()).hexdigest()[:16]
    folder = os.path.join(tempfile.gettempdir(), "tex2ldraw-cut")
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{os.path.splitext(os.path.basename(path))[0]}-{key}.png")
    if not os.path.isfile(dest):
        Image.fromarray(out, "RGBA").save(dest)
    return dest


def own_outline(path: str, o: OwnSticker) -> tuple[Polygon, str, str]:
    """(outline in texture px, the image to convert, what the outline was made from)."""
    from PIL import Image
    rgba = np.array(Image.open(path).convert("RGBA"))
    h, w = rgba.shape[:2]
    per_px = o.ldu_per_px(w)
    note = ""
    if o.outline == "color":
        near = np.abs(rgba[..., :3].astype(float) - o.rgb()).max(-1) <= o.tolerance
        line = near & (rgba[..., 3] > 127)
        if not line.any():
            raise ValueError(f"No pixels of the cut colour {o.color} in the image "
                             f"(within {o.tolerance} of it): pick the colour the cut line is drawn in")
        outer = _mask_polygon(line)
        outer = _biggest(outer)
        filled = Polygon(outer.exterior.coords)  # the cut line and all inside it
        # the cut runs along the middle of the line: in by half its width
        width = float(line.sum()) / max(outer.exterior.length, 1e-9)
        shape = filled.buffer(-width / 2, join_style=2)
        shape = _biggest(shape) if not shape.is_empty else filled
        image = _cut_image(path, rgba, line)
        note = f"Outline: the {o.color} cut line ({width * per_px:.2f} LDU wide), not printed"
    else:
        printed = rgba[..., 3] > 127
        if not printed.any():
            raise ValueError("The image has nothing printed: its outline needs some print")
        shape = _mask_polygon(printed).buffer(o.margin / per_px, join_style=1, quad_segs=4)
        pieces = getattr(shape, "geoms", [shape])
        if len(pieces) > 1:
            note = f", {len(pieces) - 1} piece{'s' if len(pieces) > 2 else ''} apart from the rest left out"
        shape = _biggest(shape)
        image = path
        note = f"Outline: the print and {o.margin:g} LDU round it" + note
    shape = shape.simplify(max(0.25, 0.05 / per_px))  # no corners a hair apart (a margin's rounding)
    return Polygon(shape.exterior.coords), image, note


def own_surface(path: str, o: OwnSticker, backs: bool = True) -> tuple[Surface, str]:
    """A sticker of your own image (OwnSticker): (its surface, the image to convert: path, or a copy
    with the cut line clear). The top at y = -thickness, the origin in the middle of the underside,
    image right along +x and down along +z, as the sheets' stickers lie."""
    from PIL import Image
    w, h = Image.open(path).size
    outline, image, note = own_outline(path, o)
    s_ = o.ldu_per_px(w)
    x0, y0, x1, y1 = outline.bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    M = np.array([[s_, 0, -cx * s_], [0, 0, -o.thickness], [0, s_, -cy * s_]], float)
    ring = np.array(outline.exterior.coords[:-1])
    size = ((x1 - x0) * s_, (y1 - y0) * s_)
    s = Surface(f"own-sticker-{os.path.splitext(os.path.basename(path))[0]}", [Cell(ring, M, True)], (w, h),
                mapping=f"{note}; {size[0]:.1f} x {size[1]:.1f} LDU, {o.thickness:g} LDU thick")
    s.extra["size"] = size
    x, z = size[0] / STUD, size[1] / STUD
    s.extra["title"] = f"Sticker {z:4.1f} x {x:4.1f} with Pattern"
    back = (flat_back(Polygon(np.c_[ring, np.ones(len(ring))] @ M[[0, 2]].T)) if backs and o.thickness == THICKNESS
            else "sticker backs off" if not backs else f"LDraw's backs are {THICKNESS:g} LDU thick")
    if isinstance(back, str):
        s.base_lines = base_lines(s)
        s.extra["back"] = f"no LDraw back: {back}"
        return s, image
    name, R, c, xz, iou = back
    A = M[[0, 2]]
    s.cells = [Cell((xz - A[:, 2]) @ np.linalg.inv(A[:, :2]).T, M, True)]
    s.base_lines = ["0 // Sticker back", ref_line(R, c, f"s\\{name}.dat")]
    s.mapping += f", on LDraw's back {name}.dat"
    s.extra["back"] = f"s\\{name}.dat (shape {iou:.0%} the same)"
    return s, image


def own_part_text(faces, s: Surface, *, name: str, main_color: int | None = None, prims=None, header=None,
                  texmap=None) -> tuple[str, int]:
    """Your own sticker's .dat text from the pipeline's faces on own_surface(), and its face count."""
    from . import ldraw_out
    return ldraw_out.part_text(part_groups(faces, s, main_color, prims), title=s.extra.get("title", ""), name=name,
                               base_lines=s.base_lines, cond_lines=False, header=header, texmap=texmap)


# -- LDraw's sticker backs ---------------------------------------------------------------
# A sticker's sides and underside are a shared subpart (the draft sticker standard):
# s\stickerback<ZZZ>x<XXX>[a-z].dat for flat ones (size in tenths of a stud, the long
# side second, origin in the middle of the underside, top at y = -0.25), and
# s\<part>bNN.dat for formed ones (bottom and sides only, in the part's frame).
BACK_IOU = 0.97     # flat: outline overlap (intersection over union) to take a back
BACK_FIT = 1.0      # formed: LDU, median distance of the back's underside from LEGO's
BACK_OWN = 2.0      # formed: ... and for a back in its own place that lies on the part there
BACK_OFF = 0.1      # formed: LDU, how far any of the back's underside may be off the part
BACK_AREA = 0.15    # formed: underside areas this close (LDraw's are nominal, LEGO's often smaller)
BACK_SNAP = 0.25    # flat: LDU, offsets of the back from the sticker's origin smaller than this are 0


def _turn_y(deg: float) -> np.ndarray:
    """deg about Y, as P @ R."""
    a = np.radians(deg)
    c, s = round(np.cos(a)), round(np.sin(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def _backs() -> tuple[str, frozenset[str]]:
    from . import config
    from .ldraw_lib import sticker_backs
    lib = config.ldraw_dir()
    return lib, (sticker_backs(lib) if lib and os.path.exists(lib) else frozenset())


@lru_cache(maxsize=256)
def _back_tris(name: str, lib: str) -> np.ndarray:
    from .ldraw_lib import flatten_text
    return flatten_text(f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\{name}.dat", lib=lib).tris


def _turn_xz(xz: np.ndarray, R: np.ndarray) -> np.ndarray:
    return (np.c_[xz[:, 0], np.zeros(len(xz)), xz[:, 1]] @ R)[:, [0, 2]]


@lru_cache(maxsize=256)
def _flat_outline(name: str, lib: str):
    """A flat back's underside (y = 0) outline in (x, z), or None."""
    under = [t[:, [0, 2]] for t in _back_tris(name, lib) if np.abs(t[:, 1]).max() < 1e-3]
    polys = [Polygon(t).buffer(0) for t in under if abs(Polygon(t).area) > 1e-9]
    if not polys:
        return None
    return _biggest(unary_union(polys).buffer(1e-4).buffer(-1e-4))  # closes rounding cracks


def _iou(a, b) -> float:
    return a.intersection(b).area / max(a.union(b).area, 1e-9)


def flat_back(outline: Polygon) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, float] | str:
    """(name, R, c, outline, overlap) of the flat LDraw back with the sticker's outline (x, z LDU):
    placed at P @ R + c, its outline in the sticker's (x, z). Or why there is none.
    LDraw's backs come in nominal sizes (LEGO's shapes are often 1 - 2 LDU smaller), so a back
    of the size or 0.1 stud off is taken when its shape, stretched to the sticker's extent,
    overlaps the outline BACK_IOU; of those the one nearest in size."""
    lib, names = _backs()
    if not names:
        return "no sticker backs in the LDraw library"
    x0, z0, x1, z1 = outline.bounds
    X, Z = round((x1 - x0) / 2), round((z1 - z0) / 2)  # tenths of a stud (20 LDU)
    lo, hi = sorted((X, Z))
    turns = (0, 90, 180, 270) if lo == hi else (90, 270) if Z > X else (0, 180)
    mid = np.array(outline.centroid.coords[0])
    best, near = None, None
    for a in (lo - 1, lo, lo + 1):
        for b in (hi - 1, hi, hi + 1):
            base = f"stickerback{a:03d}x{b:03d}"
            for name in sorted(n for n in names if n.startswith(base) and len(n) <= len(base) + 1):
                back = _flat_outline(name, lib)
                if back is None:
                    continue
                for deg in turns:
                    R = _turn_y(deg)
                    xz = _turn_xz(np.array(back.exterior.coords[:-1]), R)
                    xz = xz - Polygon(xz).centroid.coords[0] + mid
                    q = Polygon(xz)
                    bx0, bz0, bx1, bz1 = q.bounds
                    shape = _iou(affinity.scale(q, (x1 - x0) / (bx1 - bx0), (z1 - z0) / (bz1 - bz0),
                                                origin=Point(*mid)), outline)
                    if near is None or shape > near[0]:
                        near = (shape, name)
                    iou = _iou(q, outline)
                    if shape >= BACK_IOU and (best is None or iou > best[0] + 1e-9):
                        best = (iou, name, R, xz, shape)
    if best is None:
        return (f"{near[1]}.dat is the nearest, its shape {near[0]:.0%} the same" if near
                else f"no stickerback{lo:03d}x{hi:03d}.dat (or one 0.1 stud off)")
    _, name, R, xz, shape = best
    back = _flat_outline(name, lib)
    c = mid - _turn_xz(np.array(back.centroid.coords), R)[0]
    c[np.abs(c) < BACK_SNAP] = 0.0  # LEGO's middle, give or take its mesh's rounding: LDraw's
    xz = _turn_xz(np.array(back.exterior.coords[:-1]), R) + c
    return name, R, np.array([c[0], 0.0, c[1]]), xz, shape


def _facing(pts: np.ndarray, out: np.ndarray) -> np.ndarray:
    """The polygon's corners in the order that shows it from direction out (BFC CW)."""
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    return pts if float(n @ out) < 0 else pts[::-1]


def _fmt(x: float) -> str:
    return _num(x, resolve_digits(None))


def _line(code: int, pts: np.ndarray) -> str:
    return f"{len(pts)} {code} " + " ".join(_fmt(c) for p in pts for c in p)


def base_lines(s: Surface) -> list[str]:
    """Sides and underside of the 0.25 LDU plate under the printed top, colour 16."""
    cell = s.cells[0]
    ring = Polygon(cell.poly)
    lines = ["0 // Sticker body"]
    up = np.array([0.0, -1.0, 0.0])
    for t in _triangulate_polygon(ring):
        p = np.c_[t, np.ones(3)] @ cell.affine.T
        p[:, 1] = 0.0
        lines.append(_line(16, _facing(p, -up)))
    lin = cell.affine[:, :2]
    pts = np.array(ring.exterior.coords[:-1])
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        e = b - a
        if np.hypot(*e) < 1e-9:
            continue
        nrm = np.array([e[1], -e[0]]) / np.hypot(*e)
        mid = (a + b) / 2
        if ring.contains(Point(*(mid + nrm * 1e-3))):
            nrm = -nrm  # point outwards
        out = lin @ nrm
        ta, tb = (np.r_[q, 1.0] @ cell.affine.T for q in (a, b))
        ba, bb = ta.copy(), tb.copy()
        ba[1] = bb[1] = 0.0
        lines.append(_line(16, _facing(np.array([ta, tb, bb, ba]), out)))
    return lines


def part_groups(faces, s: Surface, main_color: int | None = None, prims=None) -> list[tuple[str, list[str]]]:
    from .ldraw_out import face_lines
    return [("Print", face_lines(faces, lambda p, c: s.cells[c or 0].map(p), main_color=main_color, prims=prims))]


def part_text(faces, s: Surface, info: StickerInfo, *, title: str = "", name: str = "", author: str = "",
              main_color: int | None = None, rebrickable: str = "", prims=None, header=None,
              texmap=None) -> tuple[str, int]:
    """The flat sticker's .dat text from the pipeline's faces on surface(), and its face count.

    texmap (ldraw_out.Texmap): the print as a texture too, the faces its fallback.

    prims: the result's primitives (Result.prims), written in place of their faces."""
    from . import ldraw_out
    return ldraw_out.part_text(part_groups(faces, s, main_color, prims), title=title or info.title(),
                               name=name or info.name,
                               author=author, base_lines=s.base_lines, cond_lines=False,
                               meta=info.keywords(rebrickable), header=header, texmap=texmap)


# -- on the part ---------------------------------------------------------------
HOST_TOL = 1.0  # LDU: median distance of the part's OBJ from the LDraw part it is fitted to


@dataclass
class HostFit:
    design: str
    part: str | None    # the LDraw part (no .dat), None when none fits
    R: np.ndarray       # the OBJ (LDU, LDraw axes, as geomdump.load_obj reads it) onto the part: p @ R.T + t
    t: np.ndarray
    residual: float
    reason: str


@lru_cache(maxsize=128)
def _host_fit(design: str, root: str, stamp) -> HostFit:
    from . import autoparts, geomdump

    def none(why, res=float("inf")):
        return HostFit(design, None, np.eye(3), np.zeros(3), res, why)
    if stamp is None:
        return none(f"no OBJ of part {design} (fetch the sheet again to get it)")
    best = None
    for part in autoparts.ldraw_candidates(design):
        try:
            R, t, res = geomdump.part_fit(design, part + ".dat", root)
        except Exception:  # noqa: BLE001 - a candidate that does not load is skipped
            continue
        if best is None or res < best[3]:
            best = (part, R, t, res)
        if res < 0.2:
            break
    if best is None:
        return none(f"no LDraw part for {design}")
    part, R, t, res = best
    if res > HOST_TOL:
        return none(f"{part}.dat fits part {design} badly ({res:.2f} LDU)", res)
    return HostFit(design, part, R, t, res, f"on {part}.dat (fit {res:.2f} LDU)")


def host_fit(design: str) -> HostFit:
    """The LDraw part a sticker's part is, and how its OBJ sits on it."""
    from . import config, geomdump
    root = config.geomdump_dir()
    path = geomdump.obj_path(design, root)
    return _host_fit(design, root, (path, os.path.getmtime(path)) if path else None)


def pose(placement: dict, fit: HostFit) -> tuple[np.ndarray, np.ndarray]:
    """(M, c): a point P of the sticker's .dat lands on the LDraw part at P @ M + c."""
    Rr, tr = np.array(placement["R"], float), np.array(placement["t"], float)
    M, c = AXES @ Rr @ AXES @ fit.R.T, (tr @ AXES * LDU_PER_LDD) @ fit.R.T + fit.t
    if placement.get("flat") and fit.part and placement.get("mesh"):
        v = _mesh(placement["mesh"])[0] @ AXES * LDU_PER_LDD
        M, c = _seated(fit.part, M.tobytes(), c.tobytes(), np.ascontiguousarray(v[:, [0, 2]]).tobytes())
    return M, c


SEAT_ANGLE = 4.0  # degrees: a flat sticker is turned this far at most to lie on the LDraw part's face
SEAT_CENTRE = 1.0  # LDU: a flat sticker this near the middle of the face it lies on is put in the middle


@lru_cache(maxsize=256)
def _seated(part: str, M: bytes, c: bytes, xz: bytes) -> tuple[np.ndarray, np.ndarray]:
    """(M, c) of a flat sticker turned and moved onto the face of the LDraw part under it.

    LEGO's part is not LDraw's: a slope's face is a degree or two off, and the sticker placed
    as LEGO has it stands off the face at one end (nearly 1 LDU on 5404). Left as it is where
    the part can't be read, or the sticker isn't over one flat face of it."""
    from . import config
    from .lego_parts import _closest
    M, c = np.frombuffer(M).reshape(3, 3).copy(), np.frombuffer(c).copy()
    xz = np.frombuffer(xz).reshape(-1, 2)
    lib = config.ldraw_dir()
    host = _host_tris(part, lib) if lib and os.path.exists(lib) else None
    if host is None or not len(host) or len(xz) < 3:
        return M, c
    und = np.c_[xz[:, 0], np.zeros(len(xz)), xz[:, 1]] @ M + c
    up = np.array([0.0, -1.0, 0.0]) @ M
    of, PN, PD = _planes(host)
    d, k = _closest(und, host)
    ids, cnt = np.unique(of[k], return_counts=True)
    i = ids[cnt.argmax()]
    N, D = (PN[i], PD[i]) if PN[i] @ up > 0 else (-PN[i], -PD[i])
    cos = float(np.clip(N @ up, -1, 1))
    if cnt.max() < 0.8 * len(und) or cos < np.cos(np.radians(SEAT_ANGLE)) or d.max() > HOST_REACH:
        return M, c
    axis = np.cross(up, N)
    sn = np.linalg.norm(axis)
    R = np.eye(3)
    if sn > 1e-9:  # Rodrigues: up onto N
        k_ = axis / sn
        K = np.array([[0, -k_[2], k_[1]], [k_[2], 0, -k_[0]], [-k_[1], k_[0], 0]])
        R = np.eye(3) + sn * K + (1 - cos) * K @ K
    mid = und.mean(0)
    M2, c2 = M @ R.T, (c - mid) @ R.T + mid
    c2 = c2 - (N @ c2 - D) * N
    # LEGO's instructions have a sticker a fraction of an LDU off the middle of a tile (releases
    # #58: 0.0003 0 -0.5008 on 87079): in the middle of its face when it is nearly there
    face = host[of == i].reshape(-1, 3)
    on = np.c_[xz[:, 0], np.zeros(len(xz)), xz[:, 1]] @ M2 + c2
    off = (face.min(0) + face.max(0)) / 2 - (on.min(0) + on.max(0)) / 2
    off = off - (N @ off) * N
    if np.linalg.norm(off) <= SEAT_CENTRE:
        c2 = c2 + off
    M2[np.abs(M2) < 1e-9] = 0.0
    return M2, c2


def _num(x: float, digits: int) -> str:
    s = f"{round(float(x), digits):.{digits}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def ref_line(M: np.ndarray, c: np.ndarray, name: str, color: int = 16) -> str:
    """A type 1 line placing name at P @ M + c."""
    return (f"1 {color} " + " ".join(_fmt(v) for v in c) + " "
            + " ".join(_num(v, 6) for v in M.T.ravel()) + f" {name}")


IDENTITY = (np.eye(3), np.zeros(3))


# -- formed stickers -------------------------------------------------------------
def _key(p) -> tuple:
    return tuple(np.round(p, 5))


def _mesh(m: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.array(m["v"], float).reshape(-1, 3), np.array(m["vt"], float).reshape(-1, 2),
            np.array(m["f"], int).reshape(-1, 3))


def formed_names(info: StickerInfo) -> dict[str, str]:
    """Placed sticker (its brick uuid) -> formed file name, for the placements LEGO bent.
    One file per distinct forming: the same part and the same place on it share one."""
    out, seen = {}, {}
    for p in info.placements():
        if p.get("flat", True) or not p.get("mesh"):
            continue
        k = (p["host"], tuple(np.round(p["R"], 3).ravel()), tuple(np.round(p["t"], 2)))
        if k not in seen:
            seen[k] = f"{info.element}{letters(info.index)}c{len(seen) + 1:02d}.dat"
        out[p["brick"]] = seen[k]
    return out


def formed_placements(info: StickerInfo) -> list[tuple[str, dict]]:
    """(file name, placement) for each distinct formed sticker."""
    names, out = formed_names(info), {}
    for p in info.placements():
        n = names.get(p["brick"])
        if n and n not in out:
            out[n] = p
    return list(out.items())


def _outward(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(triangle normals, vertex normals) pointing away from the part (the sticker's +y), LDD frame.
    Vertices at the same place share one normal, so the body under a seam stays closed."""
    tn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (tn @ [0, 1, 0]).sum() < 0:  # LEGO's winding faces the part: turn them all
        tn = -tn
    keys = [_key(p) for p in v]
    acc: dict = {}
    for i, tri in enumerate(f):
        for k in tri:
            acc[keys[k]] = acc.get(keys[k], 0) + tn[i]
    vn = np.array([acc.get(k, np.array([0.0, 1.0, 0.0])) for k in keys], float)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12
    return tn, vn


def formed_surface(info: StickerInfo, placement: dict, fit: HostFit, w: int, h: int,
                   backs: bool = True) -> Surface:
    """The bent sticker's printed top as cells, in the LDraw part's frame: on LDraw's back for
    the part when one fits LEGO's placed mesh (formed_back), else on that mesh with a 0.25 LDU
    body of our own under it as base lines."""
    from .lego_parts import _merge_cells
    v, vt, f = _mesh(placement["mesh"])
    tn, vn = _outward(v, f)
    M, c = pose(placement, fit)

    def ld(p):
        return (p @ AXES * LDU_PER_LDD) @ M + c
    top, bottom = ld(v), ld(v - vn * THICKNESS / LDU_PER_LDD)
    out = (tn @ AXES) @ M  # outward, in the LDraw part's frame (M is a rotation)
    px = _px(vt, w, h)
    name = f"sticker-{info.element}-{info.index}-formed"
    back = formed_back(fit.part, bottom[f]) if backs else "sticker backs off"
    if not isinstance(back, str):
        return _on_back(name, back, top[f], px[f], out, (w, h))
    on = _on_host(name, top, px, f, out, fit.part, (w, h))
    if on is not None:
        on.extra["back"] = f"no LDraw back: {back}"
        return on
    top, bottom = _onto_host(top, (vn @ AXES) @ M, f, fit.part)
    tris, pxs, kept = [], [], []
    for i, tri in enumerate(f):
        P, Q = top[tri], px[tri]
        if np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])) < 1e-9 or abs(Polygon(Q).area) < 1e-9:
            continue
        o = _wound(P, out[i])
        tris.append(P[o])
        pxs.append(Q[o])
        kept.append(i)
    cells = [Cell(np.array(cd["poly"], float), np.array(cd["affine"], float), bool(cd["flip"]))
             for cd in _merge_cells(tris, pxs, tol=1e-3)]
    s = Surface(name, cells, (w, h), mapping=f"Placed sticker on {fit.part}.dat")
    s.base_lines = _formed_body(top, bottom, f[kept], out[kept])
    s.extra["back"] = f"no LDraw back: {back}"
    return s


HOST_REACH = 1.5  # LDU: how far LDraw's part may be from LEGO's under a sticker and still be followed
HOST_CLEAR = 0.05  # LDU: the least a formed sticker's top is over the part
HOST_LIFT = 0.15   # LDU: the most a corner is lifted for that in one go


@lru_cache(maxsize=32)
def _host_tris(part: str, lib: str) -> np.ndarray | None:
    from .ldraw_lib import flatten_text
    try:
        return _solid(flatten_text(f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 {part}.dat", lib=lib).tris)
    except Exception:  # noqa: BLE001 - no part to follow: LEGO's own heights stay
        return None


FOLD_SNAP = 0.15  # LDU: a corner of LEGO's mesh this near a fold of the part lies on it
PLAIN_SLACK = 0.05  # LDU: a corner with one colour round it goes when the bent sticker's form moves less than this
BODY_SLACK = 0.1  # LDU: how far a bent sticker's underside may lie off the part, to be in fewer faces
JOIN = 0.01       # _on_host: how much a corner where planes meet is held where it is


FLAT_ANGLE = 1.5   # degrees: facets of the part this near one plane are one flat stretch for a sticker
FLAT_DIST = 0.08   # LDU: ... with their corners this near it (a third of the sticker's thickness)


def _planes(tris: np.ndarray, angle: float = FLAT_ANGLE, dist: float = FLAT_DIST) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(flat stretch of each triangle, the stretches' unit normals, their offsets n . x).
    A stretch is the plane of its largest triangle with every triangle within `angle` degrees
    and `dist` LDU of it, wherever on the part (the two colours of a dual mould part, and the
    two triangles a slightly twisted quad is written as): a sticker lies flat across them and
    is only cut where the part really folds."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(n, axis=1)
    n = n / (area[:, None] + 1e-12)
    d = np.einsum("ij,ij->i", n, tris[:, 0])
    flip = n[np.arange(len(n)), np.abs(n).argmax(1)] < 0  # one way round, so both windings are one plane
    n[flip], d[flip] = -n[flip], -d[flip]
    cos = np.cos(np.radians(angle))
    of, N, D = np.full(len(tris), -1), [], []
    for i in np.argsort(-area):
        if N:
            NN, DD = np.array(N), np.array(D)
            off = np.abs(tris[i] @ NN.T - DD).max(0)
            hit = np.flatnonzero((NN @ n[i] > cos) & (off < dist))
            if len(hit):
                of[i] = hit[np.argmin(off[hit])]
                continue
        of[i] = len(N)
        N.append(n[i]); D.append(d[i])
    return of, np.array(N), np.array(D)


def _meeting(pieces: list, tol: float = 2e-3) -> list:
    """The pieces (corners, px, plane, outward) with every corner of one that lies inside
    another's edge made a corner of that one too: it is cut there, its px taken along the edge."""
    from scipy.spatial import cKDTree
    one: dict = {}
    for P, _, _, _ in pieces:
        for x in P:
            one.setdefault(tuple(np.round(x, 3)), x)
    pts = np.array(list(one.values()))
    kd = cKDTree(pts)
    out, todo = [], [(P, Q, pid, o, 0) for P, Q, pid, o in pieces]
    while todo:
        P, Q, pid, o, depth = todo.pop()
        best = None
        for k in range(3 if depth < 12 else 0):
            a, b = P[k], P[(k + 1) % 3]
            d = b - a
            L = float(np.linalg.norm(d))
            if L < 0.05:
                continue
            for j in kd.query_ball_point((a + b) / 2, L / 2):
                w = pts[j]
                u = float((w - a) @ d) / (L * L)
                if min(u, 1 - u) * L > 0.02 and np.linalg.norm(a + u * d - w) < tol \
                        and (best is None or abs(u - 0.5) < abs(best[1] - 0.5)):
                    best = (k, u, w)
            if best is not None:
                break
        if best is None:
            out.append((np.array([one[tuple(np.round(x, 3))] for x in P]), Q, pid, o))
            continue
        k, u, w = best
        j, m = (k + 1) % 3, (k + 2) % 3
        q = Q[k] + u * (Q[j] - Q[k])
        todo.append((np.array([P[k], w, P[m]]), np.array([Q[k], q, Q[m]]), pid, o, depth + 1))
        todo.append((np.array([w, P[j], P[m]]), np.array([q, Q[j], Q[m]]), pid, o, depth + 1))
    return out


def _plain_body(cells: list, normals: list, under: dict, straight: float = 1e-3) -> list[str] | None:
    """The body under a bent sticker's cells with as few faces as it takes: each cell's underside
    its outline with only the corners that are corners somewhere (not the ones along a straight
    edge or fold), and one side under each straight run of the sticker's edge. under: texture px
    of a corner -> (where its underside is, where its top is). None when a corner isn't in it."""
    from .unroll import _triangulate
    from scipy.spatial import cKDTree
    known = np.array(list(under))
    kd, vals = cKDTree(known), list(under.values())
    rings = []
    for c, o in zip(cells, normals):
        d, k = kd.query(np.asarray(c.poly, float))
        if d.max() > 0.05:  # px: a corner of the outline that is no corner of a piece
            return None
        got = [vals[i] for i in k]
        same = [np.abs(got[i][0] - got[i - 1][0]).max() < 1e-3 for i in range(len(got))]  # corners at one place
        if len(got) - sum(same) < 3:
            continue
        c = Cell(np.asarray(c.poly, float)[~np.array(same)], c.affine)
        got = [g for g, x in zip(got, same) if not x]
        rings.append((np.asarray(c.poly, float), np.array([x[0] for x in got]), np.array([x[1] for x in got]), o))

    def key(x):
        return tuple(np.round(x, 3))

    def bent(a, b, c):  # b off the line a - c
        e = c - a
        L = np.linalg.norm(e)
        return L < 1e-9 or np.linalg.norm(np.cross(b - a, e)) / L > straight or (b - a) @ e < 0 or (b - c) @ e > 0
    keep, uses = set(), {}
    for _, B, T, _ in rings:
        n = len(B)
        for i in range(n):
            if bent(B[i - 1], B[i], B[(i + 1) % n]) or bent(T[i - 1], T[i], T[(i + 1) % n]):
                keep.add(key(B[i]))
            e = frozenset((key(B[i]), key(B[(i + 1) % n])))
            uses[e] = uses.get(e, 0) + 1
    for _, B, _, _ in rings:  # where the sticker's edge meets a fold, both keep the corner
        n = len(B)
        for i in range(n):
            before = uses[frozenset((key(B[i - 1]), key(B[i])))] == 1
            after = uses[frozenset((key(B[i]), key(B[(i + 1) % n])))] == 1
            if before != after:
                keep.add(key(B[i]))
    flat = []
    for Q, B, T, o in rings:
        o = np.asarray(o, float) / (np.linalg.norm(o) + 1e-12)
        n = len(B)
        idx = [i for i in range(n) if key(B[i]) in keep]
        if len(idx) < 3:
            return None
        at = {tuple(np.round(Q[i], 6)): B[i] for i in idx}
        tris = _triangulate(Q[idx])
        if not len(tris):
            return None
        for t in tris:
            pts = [at.get(tuple(np.round(q, 6))) for q in t]
            if any(x is None for x in pts):
                return None
            pts = np.array(pts)
            if np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])) > 1e-9:
                flat.append(_facing(pts, -o))
    # the sticker's edge, in order round it: every corner's underside and top
    nxt, top_of, pos_of = {}, {}, {}
    for _, B, T, _ in rings:
        n = len(B)
        for i in range(n):
            j = (i + 1) % n
            ka, kb = key(B[i]), key(B[j])
            if uses[frozenset((ka, kb))] == 1:
                nxt.setdefault(ka, []).append(kb)
                nxt.setdefault(kb, []).append(ka)
                top_of[ka], top_of[kb], pos_of[ka], pos_of[kb] = T[i], T[j], B[i], B[j]
    if not nxt or any(len(v) != 2 for v in nxt.values()):
        return None
    # the underside is never seen: as few triangles as stay within BODY_SLACK of the part (inside
    # the sticker's own thickness), its edge within half of that of where it was
    from . import mesh_tools
    V, F, R = mesh_tools.simplify(*mesh_tools.from_tris(np.array(flat), weld=2e-3), BODY_SLACK,
                                  hold=1.0 / BODY_SLACK ** 2)
    lines = ["0 // Sticker body"] + [_line(16, t) for t in mesh_tools.to_tris(V, F)]
    # a side under each stretch of the edge between two corners the underside kept: a fan from
    # one of them to the corners of the top along it
    count: dict = {}
    for f in F:
        for k in range(3):
            e = (int(f[k]), int(f[(k + 1) % 3]))
            count[e] = count.get(e, 0) + 1
    names = list(nxt)
    rim = cKDTree(np.array([pos_of[k] for k in names]))

    def on_rim(x):  # the edge's corner at x, or None
        d, i = rim.query(x)
        return names[i] if d < 5e-3 else None
    open_ = [e for e in count if (e[1], e[0]) not in count]
    kept = {on_rim(V[i]) for e in open_ for i in e} - {None}
    for a, b in open_:
        ka, kb = on_rim(V[a]), on_rim(V[b])
        if ka is None or kb is None:  # a crack inside the underside (closed when it is saved)
            continue
        run = None
        for first in nxt[ka]:  # the way round from a that reaches b before another kept corner
            path, prev, cur = [ka], ka, first
            while cur not in kept and len(path) <= len(nxt):
                path.append(cur)
                prev, cur = cur, next((x for x in nxt[cur] if x != prev), nxt[cur][0])
            if cur == kb and (run is None or len(path) < len(run)):
                run = path + [kb]
        if run is None:
            return None
        for i, j in zip(run, run[1:]):
            t = np.array([pos_of[ka], top_of[i], top_of[j]])
            if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-9:
                lines.append(_line(16, t))
        lines.append(_line(16, np.array([pos_of[ka], top_of[kb], pos_of[kb]])))
    return lines


def _on_host(name: str, top: np.ndarray, px: np.ndarray, f: np.ndarray, out: np.ndarray, part: str,
             size: tuple[int, int]) -> Surface | None:
    """LEGO's placed sticker laid on the LDraw part's own facets, or None when the part can't be read.

    LEGO's mesh is cut where LEGO's part folds, and its part is not LDraw's: laid on as it is,
    the print is in hundreds of cells that meet a hair off the part's folds. Here each of its
    triangles is cut along the folds of the LDraw part under it (the plane through a fold that
    halves the angle), and every piece lies flat on its facet's plane, THICKNESS over it. The
    pieces over one plane then make one cell, so the print is only cut where the part folds."""
    from . import config
    from .lego_parts import _closest, _shoelace
    from .unroll import _triangulate
    lib = config.ldraw_dir()
    host = _host_tris(part, lib) if lib and os.path.exists(lib) else None
    if host is None or not len(host):
        return None
    of, PN, PD = _planes(host)
    hn = np.cross(host[:, 1] - host[:, 0], host[:, 2] - host[:, 0])
    hn /= np.linalg.norm(hn, axis=1, keepdims=True) + 1e-12
    B = np.array([[a, b, 1 - a - b] for a in np.linspace(0.04, 0.92, 5) for b in np.linspace(0.04, 0.92, 5)
                  if a + b < 0.97])

    def planes_at(P, o):  # the plane under each point, -1 where the part's nearest face is not under it
        d, k = _closest(P, host)
        return np.where((np.abs(hn[k] @ o) > 0.5) & (d < HOST_REACH), of[k], -1)

    def facing(i, o):  # plane i as (normal, offset) with its normal the sticker's way
        sgn = 1.0 if PN[i] @ o > 0 else -1.0
        return PN[i] * sgn, PD[i] * sgn

    pieces = []  # (corners 3 x 3, their texture px 3 x 2, plane, outward)

    def split(P, Q, o, depth=0, skip=frozenset(), ban=frozenset(), prefer=-1):
        e = np.linalg.norm(P - np.roll(P, -1, 0), axis=1).max()
        # (a sliver thinner than a hundredth of an LDU is left out: both its sides meet there anyway)
        if np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])) < 0.01 * e or abs(_shoelace(Q)) < 1e-9:
            return
        S = B @ P
        ids = planes_at(S, o)
        # a fold line decides which of its two planes a piece is on, not the nearest facet (the
        # planes are each a stretch of facets, and meet a little off where those do)
        got = ids[(ids >= 0) & ~np.isin(ids, list(ban))]
        if not len(got):
            pieces.append((P, Q, prefer, o))
            return
        vals, cnt = np.unique(got, return_counts=True)
        order = [int(v) for v in vals[np.argsort(-cnt)]]
        if prefer >= 0 and prefer in order:
            order.remove(prefer)
            order.insert(0, prefer)
        pair = next(((a, b) for i, a in enumerate(order) for b in order[i + 1:]
                     if frozenset((a, b)) not in skip), None) if depth < 8 else None
        if pair is None:
            pieces.append((P, Q, order[0], o))
            return
        a, b = pair
        done = skip | {frozenset(pair)}
        (na, da), (nb, db) = facing(a, o), facing(b, o)
        u = np.cross(na, nb)
        if np.linalg.norm(u) < 0.01:  # two planes side by side (a step), no fold between them
            return split(P, Q, o, depth + 1, done, ban, prefer)
        x0 = np.linalg.solve(np.array([na, nb, u]), [da, db, u @ P.mean(0)])
        m = (na - nb) / np.linalg.norm(na - nb)  # the plane through the fold that halves its angle
        gs = (S - x0) @ m
        sa = float(gs[ids == a].sum() - gs[ids == b].sum())  # the side plane a's facets are on
        if sa == 0:
            return split(P, Q, o, depth + 1, done, ban, prefer)
        sa = 1.0 if sa > 0 else -1.0
        g = (P - x0) @ m
        g[np.abs(g) < FOLD_SNAP] = 0.0
        if (g >= 0).all() or (g <= 0).all():
            mine, other = (a, b) if g.sum() * sa >= 0 else (b, a)
            return split(P, Q, o, depth + 1, done, ban | {other}, mine if prefer < 0 or prefer == other else prefer)
        for sgn in (1.0, -1.0):
            mine, other = (a, b) if sgn == sa else (b, a)
            ring_p, ring_q = [], []
            for i in range(3):
                j = (i + 1) % 3
                if g[i] * sgn >= 0:
                    ring_p.append(P[i]); ring_q.append(Q[i])
                if g[i] * g[j] < 0:
                    t = g[i] / (g[i] - g[j])
                    if i > j:  # the same point from both triangles on the edge
                        t = 1 - t
                        ring_p.append(P[j] + t * (P[i] - P[j])); ring_q.append(Q[j] + t * (Q[i] - Q[j]))
                    else:
                        ring_p.append(P[i] + t * (P[j] - P[i])); ring_q.append(Q[i] + t * (Q[j] - Q[i]))
            for k in range(1, len(ring_p) - 1):
                split(np.array([ring_p[0], ring_p[k], ring_p[k + 1]]), np.array([ring_q[0], ring_q[k], ring_q[k + 1]]),
                      o, depth + 1, done, ban | {other}, mine if prefer < 0 or prefer == other else prefer)

    for tri, o in zip(f, out):
        split(top[tri], px[tri], o)
    if not pieces or all(pid < 0 for _, _, pid, _ in pieces):
        return None
    # a fold found in one triangle and not in its neighbour (it only clips that one's corner)
    # leaves a corner inside the neighbour's edge: the neighbour is cut there too
    pieces = _meeting(pieces)
    # each corner onto the planes of the pieces that meet at it (a fold's corner onto the line the
    # two raised planes share), nearest to where LEGO has it; the underside the same, not raised
    at: dict = {}
    for P, _, pid, o in pieces:
        for p in P:
            rec = at.setdefault(_key(p), {"p": p, "planes": {}, "o": []})
            rec["o"].append(o)
            if pid >= 0:
                rec["planes"][pid] = facing(pid, o)
    for rec in at.values():
        p, o = rec["p"], np.mean(rec["o"], axis=0)
        if rec["planes"]:
            N = np.array([n for n, _ in rec["planes"].values()])
            D = np.array([d for _, d in rec["planes"].values()])
            # where a real fold's planes meet the corner goes onto their line; planes of gentle
            # stretches meet far from where their facets do, and the corner stays near its own
            # (JOIN weighs staying against lying on every plane: a hair off them, under 0.05 LDU)
            def onto(raise_):
                x1 = p - (N[0] @ p - D[0] - raise_) * N[0]
                return x1 + np.linalg.solve(N.T @ N + JOIN * np.eye(3), N.T @ (D + raise_ - N @ x1))
            rec["bottom"], rec["top"] = onto(0.0), onto(THICKNESS)
        else:
            rec["top"], rec["bottom"] = p, p - o / (np.linalg.norm(o) + 1e-12) * THICKNESS
    from .lego_parts import _with_corners
    from .surfaces import _affine_from
    under, groups, order = {}, {}, []
    for P, Q, pid, o in pieces:
        T = np.array([at[_key(p)]["top"] for p in P])
        if np.linalg.norm(np.cross(T[1] - T[0], T[2] - T[0])) < 1e-9:
            continue
        w = _wound(T, o)
        T, Q = T[w], Q[w]
        for p, q in zip(P[w], Q):
            under[tuple(np.round(q, 3))] = (at[_key(p)]["bottom"], at[_key(p)]["top"])
        k = (pid, _shoelace(Q) > 0) if pid >= 0 else ("own", len(order))
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append((T, Q, o))
    # one cell per flat stretch (each of its parts where it lies under the sticker in several):
    # LEGO's own map of each piece kept inside it (Cell.pieces), so the print lands as LEGO has
    # it and is cut only at the stretch's edge
    corners = np.vstack([Q for g in groups.values() for _, Q, _ in g])
    cells, normals = [], []
    for k in order:
        g = groups[k]
        u = unary_union([Polygon(Q).buffer(1e-7, join_style=2) for _, Q, _ in g]).buffer(-1e-7, join_style=2)
        todo = list(getattr(u, "geoms", [u]))
        while todo:
            part_ = todo.pop()
            if part_.is_empty or part_.area < 1e-9:
                continue
            mine = [x for x in g if part_.buffer(1e-4).contains(Point(x[1].mean(0)))]
            if not mine:
                continue
            ring = None if part_.interiors or len(mine) == 1 else \
                np.round(_with_corners(np.array(part_.exterior.coords[:-1]), corners, eps=1e-5), 5)
            if ring is not None and not Polygon(ring).is_valid:
                # pinched (it touches itself at a corner): each side of the pinch a cell
                halves = Polygon(ring).buffer(0)
                if halves.geom_type == "MultiPolygon" and abs(halves.area - part_.area) < 1e-6 * part_.area:
                    todo += list(halves.geoms)
                    continue
                ring = None
            if ring is None:  # round a hole: every piece its own cell
                for T, Q, o in mine:
                    cells.append(Cell(Q, _affine_from(Q, T), bool(_shoelace(Q) > 0)))
                    normals.append(o)
                continue
            S, D = np.vstack([Q for _, Q, _ in mine]), np.vstack([T for T, _, _ in mine])
            cells.append(Cell(ring, _affine_from(S, D), bool(_shoelace(mine[0][1]) > 0),
                              pieces=[(Q, _affine_from(Q, T)) for T, Q, _ in mine]))
            normals.append(np.mean([o for _, _, o in mine], axis=0))
    s = Surface(name, cells, size, mapping=f"Placed sticker on {part}.dat")
    # the body: the underside (on the part), and a side under each edge of the outline
    lines = _plain_body(cells, normals, under)
    if lines is not None:
        s.base_lines = lines
        return s
    lines = ["0 // Sticker body"]
    for P, _, _, o in pieces:  # (the clean-up when it is saved takes the corners no side needs out again)
        pts = np.array([at[_key(p)]["bottom"] for p in P])
        if np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])) > 1e-9:
            lines.append(_line(16, _facing(pts, -o)))
    edges: dict = {}
    for P, _, _, _ in pieces:
        for a in range(3):
            j, k, o3 = _key(P[a]), _key(P[(a + 1) % 3]), _key(P[(a + 2) % 3])
            edges.setdefault(frozenset((j, k)), []).append((j, k, o3))
    for uses in edges.values():
        if len(uses) != 1:
            continue
        j, k, o3 = uses[0]
        tj, tk, to = at[j]["top"], at[k]["top"], at[o3]["top"]
        e, wv = tk - tj, to - tj
        if e @ e < 1e-12:
            continue
        away = -(wv - e * (wv @ e) / (e @ e))
        lines.append(_line(16, _facing(np.array([tj, tk, at[k]["bottom"], at[j]["bottom"]]), away)))
    s.base_lines = lines
    return s


def _onto_host(top: np.ndarray, vn: np.ndarray, f: np.ndarray, part: str) -> tuple[np.ndarray, np.ndarray]:
    """(top, bottom) of LEGO's placed sticker with its underside on LDraw's part: LEGO's sticker
    lies on LEGO's part, and LDraw's can be half an LDU off it (a windscreen's curve), which
    leaves parts of the sticker under the surface. Each corner is moved along its normal onto
    the part where that is within HOST_REACH under or over it; the corners of a triangle
    that a facet of the part still comes through are then lifted until it clears it."""
    from . import config
    from .lego_parts import _closest
    lib = config.ldraw_dir()
    tris = _host_tris(part, lib) if lib and os.path.exists(lib) else None
    if tris is None or not len(tris):
        return top, top - vn * THICKNESS

    def height(P, N):  # of P over the part's nearest face, along N; nan where that face is not under it
        d, k = _closest(P, tris)
        t = tris[k]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        cos = np.einsum("ij,ij->i", n, N)
        hgt = np.einsum("ij,ij->i", P - t[:, 0], n) * np.sign(cos)
        ok = (np.abs(cos) > 0.7) & (d < HOST_REACH) & (np.abs(d - np.abs(hgt)) < 0.05)
        return np.where(ok, hgt / np.maximum(np.abs(cos), 0.7), np.nan)
    bottom = top - vn * THICKNESS
    for _ in range(3):
        hgt = np.nan_to_num(height(bottom, vn), nan=0.0)
        bottom = bottom - vn * hgt[:, None]
    top = bottom + vn * THICKNESS
    # a facet of the part between the corners: every triangle must clear it all over, so the
    # corners of one that does not are lifted by what it lacks
    B = np.array([[a, b, 1 - a - b] for a in np.linspace(0, 1, 9) for b in np.linspace(0, 1, 9) if a + b < 1.0001])
    keys = [_key(p) for p in top]
    for _ in range(2):
        tn = np.cross(top[f[:, 1]] - top[f[:, 0]], top[f[:, 2]] - top[f[:, 0]])
        tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12
        tn *= np.sign(np.einsum("ij,ij->i", tn, vn[f].mean(1)))[:, None]
        hgt = height(np.einsum("sb,tbk->tsk", B, top[f]).reshape(-1, 3), np.repeat(tn, len(B), 0))
        with np.errstate(all="ignore"):
            low = np.nanmin(np.where(np.isfinite(hgt), hgt, np.inf).reshape(len(f), len(B)), axis=1)
        need = np.clip(HOST_CLEAR - low, 0.0, HOST_LIFT)
        lift: dict = {}
        for tri, n in zip(f, need):
            for k in tri:
                lift[keys[k]] = max(lift.get(keys[k], 0.0), float(n))
        top = top + vn * np.array([lift.get(k, 0.0) for k in keys])[:, None]
    return top, bottom


def _wound(P: np.ndarray, out: np.ndarray) -> list[int]:
    """Corner order for _merge_cells, which takes triangles wound the other way from BFC CW
    (as lego_parts' cut parts are), for a triangle seen from out."""
    return [0, 2, 1] if -np.cross(P[1] - P[0], P[2] - P[0]) @ out > 0 else [0, 1, 2]


def _rotations() -> list[np.ndarray]:
    """The 24 turns that take the axes onto the axes, no turn first."""
    from itertools import permutations, product
    out = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            R[range(3), perm] = signs
            if np.linalg.det(R) > 0:
                out.append(R)
    return sorted(out, key=lambda R: -np.trace(R))


def _title(name: str, lib: str) -> str:
    from .library import find, first_line
    path = find(os.path.join("s", name + ".dat"), lib)
    return first_line(path) if path else ""


@lru_cache(maxsize=64)
def _formed_parts(name: str, lib: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(underside triangles, side corners off it) of a formed back, or None when it is not one.
    Its sides are the 0.25 LDU strips round its edge; the rest lies on the part."""
    if "sticker back" not in _title(name, lib).lower():
        return None
    tris = _back_tris(name, lib)
    e = np.linalg.norm(tris - tris[:, [1, 2, 0]], axis=2)
    a2 = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    across = ((e > 0.8 * THICKNESS) & (e < 1.6 * THICKNESS)).any(1)  # longer where mitred round a fold
    side = (a2 / (e.max(1) + 1e-12) < 0.3) & across
    under = _solid(_weld(tris[~side & (a2 > 1e-9)]))
    if not len(under):
        return None
    on = {_key(p) for p in under.reshape(-1, 3)}
    off = {_key(p): p for p in tris[side].reshape(-1, 3) if _key(p) not in on}
    return under, np.array(list(off.values())).reshape(-1, 3)


def _weld(tris: np.ndarray, tol: float = 0.02) -> np.ndarray:
    """Corners closer than tol made one (a back's file can be a few thousandths off itself)."""
    pts = tris.reshape(-1, 3).copy()
    for i in range(len(pts)):
        d = np.linalg.norm(pts[:i] - pts[i], axis=1)
        if len(d) and d.min() < tol:
            pts[i] = pts[d.argmin()]
    return pts.reshape(tris.shape)


def _area(tris: np.ndarray) -> float:
    return float(np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum() / 2)


def _samples(tris: np.ndarray) -> np.ndarray:
    return np.vstack([tris.reshape(-1, 3), tris.mean(1)])


def _solid(tris: np.ndarray) -> np.ndarray:
    return tris[np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) > 1e-9]


def _gap(pts: np.ndarray, tris: np.ndarray) -> float:
    """Median distance of the points from the triangles."""
    from .lego_parts import _closest
    return float(np.median(_closest(pts, tris)[0]))


def _move_onto(P: np.ndarray, tris: np.ndarray, t: np.ndarray, iters: int = 12) -> np.ndarray:
    """t moved by median steps to the nearest points (as geomdump._icp)."""
    from .geomdump import _closest_on_tris
    A, B, C = tris[:, 0][None], tris[:, 1][None], tris[:, 2][None]
    for _ in range(iters):
        Q = P + t
        bary, d2 = _closest_on_tris(Q[:, None, :], A, B, C)
        k = d2.argmin(1)
        w = bary[np.arange(len(k)), k]
        near = w[:, :1] * tris[k, 0] + w[:, 1:2] * tris[k, 1] + w[:, 2:3] * tris[k, 2]
        delta = near - Q
        d = np.linalg.norm(delta, axis=1)
        step = np.median(delta[d <= max(np.percentile(d, 70), 1e-6)], axis=0)
        t = t + step
        if np.linalg.norm(step) < 1e-3:
            break
    return t


def formed_back(part: str, lego: np.ndarray):
    """(name, R, t, fit, underside, side corners) of the LDraw back s\\<part>bNN.dat that lies where
    LEGO's placed underside (triangles in the part's frame) is, placed at P @ R + t; or why none.
    Each back is tried under the 24 axis turns, in its own place (t = 0: LEGO's sticker is often
    a little off LDraw's part, and a back that lies on the part there stays) and, where it does not
    fit there, moved onto LEGO's by median steps and from there onto the part: one that then
    does not lie on it (LEGO's part curves differently, 15068) would sink into it, and is not used."""
    from .lego_parts import _closest
    lib, names = _backs()
    cands = [n for n in sorted(names) if re.fullmatch(re.escape(part.lower()) + r"b\d\d", n)]
    cands = [(n, b) for n, b in ((n, _formed_parts(n, lib)) for n in cands) if b is not None]
    if not cands:
        return f"no back for {part}"
    host = _host_tris(part, lib)
    if host is not None and not len(host):
        host = None

    def lies(P):  # on the part, all of it (True when the part can't be read)
        return host is None or float(_closest(P, host)[0].max()) < BACK_OFF
    lego = _solid(lego)
    lp, la = _samples(lego), _area(lego)
    best, why, off = None, "", ""
    for name, (under, _) in cands:
        ratio = _area(under) / la
        if abs(ratio - 1) > BACK_AREA:
            why = why or f"{name}.dat is {ratio:.0%} the size of LEGO's sticker"
            continue
        bp = _samples(under)
        for R in _rotations():
            P, U = bp @ R, under @ R
            if np.abs(np.ptp(P, 0) - np.ptp(lp, 0)).max() > 4 * BACK_FIT + 0.15 * np.ptp(lp, 0).max():
                continue  # turned the wrong way: its extent is not LEGO's

            fit = lambda t: max(_gap(P + t, lego), _gap(lp - t, U))
            t = np.zeros(3)
            res = fit(t)
            if res >= BACK_FIT and not (host is not None and res < BACK_OWN and lies(P)):
                t = _move_onto(P, lego, lp.mean(0) - P.mean(0))  # not in its own place
                if host is not None:
                    t = _move_onto(P, host, t)
                res = fit(t)
                if res < BACK_FIT and not lies(P + t):
                    off = off or f"{name}.dat does not lie on {part}.dat where LEGO's sticker is"
                    continue
            if best is None or res < best[0] - 1e-9:
                best = (res, name, R, t)
    if best is None:
        return off or why
    res, name, R, t = best
    if res >= (BACK_FIT if t.any() else BACK_OWN):
        return off or f"{name}.dat fits {res:.1f} LDU"
    under, side = dict(cands)[name]
    return name, R, t, res, under, side


def _offsets(under: np.ndarray, normals: np.ndarray) -> dict:
    """Corner -> its way to the top: THICKNESS off every face it is on (mitred where they meet)."""
    faces: dict = {}
    for tri, n in zip(under, normals):
        for p in tri:
            faces.setdefault(_key(p), []).append(n)
    off = {}
    for k, ns in faces.items():
        N = np.unique(np.round(np.array(ns), 4), axis=0)
        off[k] = np.linalg.lstsq(N, np.full(len(N), THICKNESS), rcond=1e-3)[0]
    return off


def _on_back(name: str, back, lego_top: np.ndarray, lego_px: np.ndarray, lego_out: np.ndarray,
             size: tuple[int, int]) -> Surface:
    """The print on LDraw's back: its underside pushed THICKNESS out (onto the tops of its sides),
    each corner taking LEGO's texture position at the nearest face of LEGO's placed top."""
    from .lego_parts import _closest, _merge_cells, _shoelace, _uv_at
    bname, R, t, res, under, side = back
    under, side = under @ R + t, side @ R + t
    keep = (np.linalg.norm(np.cross(lego_top[:, 1] - lego_top[:, 0], lego_top[:, 2] - lego_top[:, 0]), axis=1)
            > 1e-9) & np.array([abs(_shoelace(q)) > 1e-9 for q in lego_px])
    lego_top, lego_px, lego_out = lego_top[keep], lego_px[keep], lego_out[keep]
    # each underside face's normal pointing out, the way LEGO's nearest face does
    n = np.cross(under[:, 1] - under[:, 0], under[:, 2] - under[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    _, k = _closest(under.mean(1), lego_top)
    n *= np.where(np.einsum("ij,ij->i", n, lego_out[k]) < 0, -1.0, 1.0)[:, None]
    off = _offsets(under, n)
    top = np.array([[p + off[_key(p)] for p in tri] for tri in under])
    if len(side):  # meet the back's sides exactly
        for tri in top:
            for a in range(3):
                d = np.linalg.norm(side - tri[a], axis=1)
                if d.min() < 0.05:
                    tri[a] = side[d.argmin()]
    corners = {_key(p): p for p in top.reshape(-1, 3)}
    pts = np.array(list(corners.values()))
    _, k = _closest(pts, lego_top)
    px_of = {kk: _uv_at(p, lego_top[i], lego_px[i]) for kk, p, i in zip(corners, pts, k)}
    tris, pxs = [], []
    for tri, nn in zip(top, n):
        q = np.array([px_of[_key(p)] for p in tri])
        if np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) < 1e-9 or abs(_shoelace(q)) < 1e-9:
            continue
        o = _wound(tri, nn)
        tris.append(tri[o])
        pxs.append(q[o])
    cells = [Cell(np.array(cd["poly"], float), np.array(cd["affine"], float), bool(cd["flip"]))
             for cd in _merge_cells(tris, pxs, tol=1e-3)]
    s = Surface(name, cells, size, mapping=f"On LDraw's back {bname}.dat")
    s.base_lines = ["0 // Sticker back", ref_line(R, t, f"s\\{bname}.dat")]
    s.extra["back"] = f"s\\{bname}.dat (fit {res:.2f} LDU)"
    return s


def _formed_body(top: np.ndarray, bottom: np.ndarray, f: np.ndarray, out: np.ndarray) -> list[str]:
    lines = ["0 // Sticker body"]
    for tri, n in zip(f, out):
        lines.append(_line(16, _facing(bottom[tri], -n)))
    edges: dict = {}
    for i, tri in enumerate(f):
        for a in range(3):
            j, k = tri[a], tri[(a + 1) % 3]
            edges.setdefault(frozenset((_key(top[j]), _key(top[k]))), []).append((j, k, tri[(a + 2) % 3]))
    for uses in edges.values():
        if len(uses) != 1:
            continue
        j, k, o = uses[0]
        e, w = top[k] - top[j], top[o] - top[j]
        away = -(w - e * (w @ e) / (e @ e))  # in the triangle's plane, away from its third corner
        lines.append(_line(16, _facing(np.array([top[j], top[k], bottom[k], bottom[j]]), away)))
    return lines


def formed_text(faces, s: Surface, info: StickerInfo, part: str, *, name: str, title: str = "",
                author: str = "", main_color: int | None = None, rebrickable: str = "",
                header=None, texmap=None) -> tuple[str, int]:
    """A formed sticker's .dat text, in its part's frame (as LDraw's formed stickers are).
    header (ldraw_out.PartHeader): the flat sticker's; its title and name are this one's own.
    texmap ([ldraw_out.Texmap]): the print as textures too, the faces their fallback."""
    from dataclasses import replace
    from . import ldraw_out
    title = title or (header.title if header else "") or info.title()
    if not title.endswith("(Formed)"):
        title += " (Formed)"
    meta = [f"0 !HELP {ref_line(*IDENTITY, part + '.dat')}"] + info.keywords(rebrickable)
    header = replace(header, title="", name="") if header else None
    (label, lines), = part_groups(faces, s, main_color)
    # as a curved part's print is saved: the cells' faces meeting corner to corner (and the body's
    # sides meeting them), corners a hair apart made one, plain corners dropped, quads re-made flat
    facets = [c.points(c.poly) for c in s.cells]
    closed = ldraw_out.close_cracks([lines, s.base_lines or []])
    closed = ldraw_out.close_cracks(ldraw_out.snap_onto_edges(
        ldraw_out.merge_close_corners(closed, facets, reach=0.25, hair=0.02), facets, reach=0.25))
    closed = ldraw_out.join_quads(ldraw_out.drop_plain_corners(closed, tol=PLAIN_SLACK))
    # LEGO's bent mesh has slivers and its body's sides twist a little: what a part checker rejects
    lines, base = ldraw_out.repair_faces(ldraw_out.close_cracks(ldraw_out.repair_faces(closed)))
    return ldraw_out.part_text([(label, lines)], title=title, name=name, author=author,
                               base_lines=base, cond_lines=True, meta=meta, header=header, texmap=texmap)


# -- shortcuts: the part with its stickers -------------------------------------------
def host_groups(info: StickerInfo, others: dict[str, StickerInfo]) -> list[list[tuple[StickerInfo, dict]]]:
    """For every part instance this sticker is stuck on, all stickers (of any fetched sheet) on it."""
    keys = list(dict.fromkeys((p["set"], p.get("host_part")) for p in info.placements() if p.get("host_part")))
    groups: dict = {k: [] for k in keys}
    infos = {(i.element, i.index): i for i in others.values()}
    infos[(info.element, info.index)] = info
    for o in infos.values():
        for p in o.placements():
            k = (p["set"], p.get("host_part"))
            if k in groups:
                groups[k].append((o, p))
    return [sorted(g, key=lambda x: (x[0].element, x[0].index)) for g in groups.values()]


def shortcut(group: list[tuple[StickerInfo, dict]], rename: dict[str, str] | None = None) -> dict:
    """{"part", "lines", "stickers", "sets", "fit"} for one part instance, or {"error", "design"}
    when the part can't be placed in LDraw. rename: default file name -> the name it was saved as."""
    rename = rename or {}
    design = group[0][1]["host"]
    fit = host_fit(design)
    if fit.part is None:
        return {"error": fit.reason, "design": design}
    lines, names = [ref_line(*IDENTITY, fit.part + ".dat")], []
    for info, p in group:
        if p.get("flat", True) or not p.get("mesh"):
            name = rename.get(info.name, info.name)
            lines.append(ref_line(*pose(p, fit), name))
        else:
            name = formed_names(info)[p["brick"]]
            name = rename.get(name, name)
            lines.append(ref_line(*IDENTITY, name))
        names.append(name)
    return {"part": fit.part, "lines": lines, "stickers": names, "fit": fit.reason,
            "sets": sorted({p["set"] for _, p in group})}


def shortcuts(info: StickerInfo, others: dict[str, StickerInfo], rename: dict[str, str] | None = None) -> list[dict]:
    """The shortcuts of every part this sticker is on, one per distinct part + stickers."""
    out, seen = [], set()
    for g in host_groups(info, others):
        sc = shortcut(g, rename)
        k = tuple(sc.get("lines") or [sc.get("error", "")])
        if k not in seen:
            seen.add(k)
            out.append(sc)
    return out


def _ref_lines(path: str) -> list[str] | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [" ".join(line.split()) for line in f if line.split()[:1] == ["1"]]
    except OSError:
        return None


def shortcut_name(sc: dict, out_dir: str, taken: set[str] = frozenset()) -> str:
    """<part>dNN.dat: the same shortcut saved before keeps its number; numbers the LDraw
    library, another file in out_dir or taken (names handed out already) have are skipped."""
    from .ldraw_lib import find_file
    want = [" ".join(line.split()) for line in sc["lines"]]
    for n in range(1, 100):
        name = f"{sc['part']}d{n:02d}.dat"
        if name in taken:
            continue
        have = _ref_lines(os.path.join(out_dir, name))
        if have is not None:
            if have == want:
                return name
            continue
        if not find_file(name):
            return name
    raise ValueError(f"no free shortcut number for {sc['part']}")


def shortcut_text(sc: dict, name: str, author: str = "", header=None) -> str:
    """header (ldraw_out.PartHeader): the sticker's, for its author and licence."""
    from .autoparts import ldraw_title
    from .ldraw_out import PartHeader
    title = ldraw_title(sc["part"]) or sc["part"]
    n = len(sc["lines"]) - 1
    base = header or PartHeader(author=author)
    h = PartHeader(title=f"{title} with Sticker{'s' if n > 1 else ''}", name=name, author=base.author or author,
                   username=base.username, org="Unofficial_Shortcut", license=base.license,
                   category="Sticker Shortcut", keywords=[f"Set {s}" for s in sc.get("sets", [])])
    return "\n".join(h.lines() + sc["lines"]) + "\n"


# -- everything one sticker's save writes besides the flat part ----------------------
def extra_parts(info: StickerInfo, mesh_for, size: tuple[int, int], *, others: dict[str, StickerInfo],
                out_dir: str, name: str = "", formed: bool = True, with_shortcuts: bool = True,
                backs: bool = True, title: str = "", author: str = "", main_color: int | None = None,
                rebrickable: str = "", header=None, texmaps=None) -> list[dict]:
    """Formed stickers and shortcuts for a sticker: [{"kind", "name", "text", "faces"?, "needs"?,
    "back"?, "pics"?}] or {"kind", "error"} for the ones that can't be made. texmaps(file name,
    mesh result) -> ([ldraw_out.Texmap] or None, [pictures]) gives a formed sticker its print as
    textures too; the pictures it needs besides the flat sticker's come back as "pics".
    mesh_for(surface) runs the
    pipeline on the sticker's texture with that surface (the same colours as the flat part).
    name: the file name the flat part is saved as (shortcuts point to it). backs: formed
    stickers on LDraw's sticker backs where one fits ("back" says which, or why none)."""
    out = []
    w, h = size
    written = {name or info.name}
    if formed:
        for fname, p in formed_placements(info):
            fit = host_fit(p["host"])
            if fit.part is None:
                out.append({"kind": "formed", "name": fname, "error": fit.reason})
                continue
            res = mesh_for(formed_surface(info, p, fit, w, h, backs))
            tm, fpics = texmaps(fname, res) if texmaps else (None, [])
            text, n = formed_text(res.faces, res.surface, info, fit.part, name=fname, title=title, author=author,
                                  main_color=main_color, rebrickable=rebrickable, header=header, texmap=tm)
            out.append({"kind": "formed", "name": fname, "text": text, "faces": n, "part": fit.part,
                        "back": res.surface.extra.get("back", ""), **({"pics": fpics} if fpics else {})})
            written.add(fname)
    if with_shortcuts:
        rename = {info.name: name} if name and name != info.name else {}
        for sc in shortcuts(info, others, rename):
            if "error" in sc:
                out.append({"kind": "shortcut", "error": f"part {sc['design']}: {sc['error']}"})
                continue
            if not formed and any(n not in written and not os.path.isfile(os.path.join(out_dir, n))
                                  for n in sc["stickers"] if re.search(r"c\d\d\.dat$", n)):
                continue  # it would need a formed sticker that is not made
            sname = shortcut_name(sc, out_dir, written)
            needs = [n for n in sc["stickers"] if n not in written and not os.path.isfile(os.path.join(out_dir, n))]
            out.append({"kind": "shortcut", "name": sname, "text": shortcut_text(sc, sname, author, header),
                        "part": sc["part"], "needs": needs})
            written.add(sname)
    return out
