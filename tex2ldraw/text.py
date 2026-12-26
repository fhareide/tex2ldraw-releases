"""Recognised text redrawn from font outlines (Options.text).

The words ocr.py reads are matched letter by letter to the print's ink: each letter's ink blob
(connected pixels of the word's colour) gets that character's glyph from a font, scaled to fill
the blob's box. The font is the one whose glyphs cover the ink best, of a list of common
display fonts that are installed (FONTS), or the one asked for.

In build_mesh the ink is first painted over with the colour round the word (erase), the rest
is traced as usual, and the glyphs are then laid over the traced regions (overlay): the
regions lose what the glyphs cover, and all outlines are noded together so neighbours share
every vertex. Straight strokes come out exactly straight, curves as the font draws them.

Upright, horizontal text with one blob per letter (touching letters are split evenly); a word
whose blobs can't be matched to its letters, or that no font fits, is left traced.
"""
from __future__ import annotations

import os
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np
import shapely
from scipy import ndimage
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union

from .boundary import OUTSIDE

# Display name -> file names to look for (Windows, macOS, Linux spellings). Auto picks among these.
FONTS = {
    "Arial": ["arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"],
    "Arial Bold": ["arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"],
    "Arial Black": ["ariblk.ttf", "Arial Black.ttf"],
    "Arial Rounded Bold": ["ARLRDBD.TTF", "Arial Rounded Bold.ttf"],
    "Helvetica Bold": ["Helvetica-Bold.ttf", "HelveticaNeue-Bold.ttf"],
    "Impact": ["impact.ttf", "Impact.ttf"],
    "Verdana Bold": ["verdanab.ttf", "Verdana Bold.ttf", "DejaVuSans-Bold.ttf"],
    "Tahoma Bold": ["tahomabd.ttf", "Tahoma Bold.ttf"],
    "Trebuchet Bold": ["trebucbd.ttf", "Trebuchet MS Bold.ttf"],
    "Segoe UI Bold": ["segoeuib.ttf"],
    "Segoe UI Black": ["seguibl.ttf"],
    "Calibri Bold": ["calibrib.ttf"],
    "Franklin Gothic Demi": ["FRADM.TTF"],
    "Franklin Gothic Heavy": ["FRAHV.TTF"],
    "Gill Sans Ultra Bold": ["GILSANUB.TTF"],
    "Berlin Sans FB Demi": ["BRLNSDB.TTF"],
    "Century Gothic Bold": ["GOTHICB.TTF"],
    "Futura Bold": ["Futura-Bold.ttf", "FUTURAB.TTF"],
    "Eras Bold": ["ERASBD.TTF"],
    "Cooper Black": ["COOPBL.TTF", "Cooper Black.ttf"],
    "Rockwell Bold": ["ROCKB.TTF", "Rockwell Bold.ttf"],
    "Comic Sans Bold": ["comicbd.ttf", "Comic Sans MS Bold.ttf"],
    "Times": ["times.ttf", "Times New Roman.ttf", "LiberationSerif-Regular.ttf"],
    "Times Bold": ["timesbd.ttf", "Times New Roman Bold.ttf", "LiberationSerif-Bold.ttf"],
    "Georgia": ["georgia.ttf", "Georgia.ttf"],
    "Georgia Bold": ["georgiab.ttf", "Georgia Bold.ttf"],
}
MIN_FIT = 0.6        # a word's letters must cover its ink at least this well (intersection / union)
MAX_SLANT = 4.0      # degrees: text boxes tilted more than this are left traced


def font_dirs() -> list[str]:
    if sys.platform == "win32":
        win = os.environ.get("WINDIR", r"C:\Windows")
        return [os.path.join(win, "Fonts"),
                os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts")]
    if sys.platform == "darwin":
        return ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
                os.path.expanduser("~/Library/Fonts")]
    return ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"),
            os.path.expanduser("~/.local/share/fonts")]


_found: dict[str, str] | None = None


def installed() -> dict[str, str]:
    """FONTS that are installed: display name -> path."""
    global _found
    if _found is None:
        files = {}
        for d in font_dirs():
            for root, _, names in os.walk(d) if os.path.isdir(d) else ():
                for n in names:
                    files.setdefault(n.lower(), os.path.join(root, n))
        _found = {}
        for name, cands in FONTS.items():
            p = next((files[c.lower()] for c in cands if c.lower() in files), None)
            if p:
                _found[name] = p
    return _found


_all: dict[str, str] | None = None
_all_thread: threading.Thread | None = None
_all_lock = threading.Lock()


def _read_all():
    global _all
    from fontTools.ttLib import TTFont
    out: dict[str, str] = {}
    for d in font_dirs():
        for root, _, names in os.walk(d) if os.path.isdir(d) else ():
            for n in sorted(names):
                if not n.lower().endswith((".ttf", ".otf", ".ttc")):
                    continue
                p = os.path.join(root, n)
                try:
                    name = TTFont(p, fontNumber=0, lazy=True)["name"].getBestFullName()
                except Exception:  # noqa: BLE001 - a broken or odd font file is just not listed
                    continue
                if name:
                    out.setdefault(name, p)
    _all = out


def all_fonts(wait: bool = False) -> dict[str, str]:
    """Every installed font by its full name ("Times New Roman Italic") -> path, for picking one
    by hand (Auto only tries FONTS). Reading them takes a couple of seconds, so it runs in the
    background: {} until it is done, unless wait."""
    global _all_thread
    with _all_lock:
        if _all is None and _all_thread is None:
            _all_thread = threading.Thread(target=_read_all, daemon=True)
            _all_thread.start()
        t = _all_thread
    if _all is None and wait and t is not None:
        t.join()
    return _all or {}


def other_fonts() -> list[str]:
    """The installed fonts that aren't in FONTS (by file), for the font menu: [] while they're read."""
    known = {os.path.normcase(p) for p in installed().values()}
    return sorted((n for n, p in all_fonts().items() if os.path.normcase(p) not in known), key=str.lower)


# ---------- glyph outlines ----------

_glyph_lock = threading.Lock()
_fonts: dict[str, object] = {}
_glyphs: dict[tuple[str, str], tuple | None] = {}


def _contours(path: str, ch: str):
    """The glyph for ch as contours of segments in font units, y up, and its exact bounds:
    ([[("L", p) | ("Q", c, p) | ("C", c1, c2, p), ...] with p0 first as ("M", p)], (x0, y0, x1, y1)),
    or None when the font has no glyph for ch or it draws nothing."""
    from fontTools.pens.basePen import BasePen
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.ttLib import TTFont
    key = (path, ch)
    with _glyph_lock:
        if key in _glyphs:
            return _glyphs[key]
        font = _fonts.get(path)
        if font is None:
            font = _fonts[path] = TTFont(path, fontNumber=0, lazy=True)
        gs = font.getGlyphSet()
        name = font.getBestCmap().get(ord(ch))
        out = None
        if name is not None:
            cs: list[list] = []

            class Pen(BasePen):
                def _moveTo(self, p):
                    cs.append([("M", p)])

                def _lineTo(self, p):
                    cs[-1].append(("L", p))

                def _qCurveToOne(self, c, p):
                    cs[-1].append(("Q", c, p))

                def _curveToOne(self, c1, c2, p):
                    cs[-1].append(("C", c1, c2, p))

            gs[name].draw(Pen(gs))
            bp = BoundsPen(gs)
            gs[name].draw(bp)
            if cs and bp.bounds and bp.bounds[2] > bp.bounds[0] and bp.bounds[3] > bp.bounds[1]:
                out = (cs, bp.bounds)
        _glyphs[key] = out
        return out


def glyph(path: str, ch: str, rect: tuple[float, float, float, float], tol: float) -> Polygon | None:
    """ch from the font at path, its ink box stretched onto rect (x0, y0, x1, y1; px, y down),
    curves flattened to within tol px. Even-odd fill."""
    got = _contours(path, ch)
    if got is None:
        return None
    cs, (u0, v0, u1, v1) = got
    x0, y0, x1, y1 = rect
    sx, sy = (x1 - x0) / (u1 - u0), (y1 - y0) / (v1 - v0)

    def T(p):
        return np.array([x0 + (p[0] - u0) * sx, y0 + (v1 - p[1]) * sy])
    shape = Polygon()
    for c in cs:
        ring = [T(c[0][1])]
        for seg in c[1:]:
            pts = [T(q) for q in seg[1:]]
            if seg[0] == "L":
                ring.append(pts[0])
                continue
            a = ring[-1]
            if seg[0] == "Q":
                dev = np.linalg.norm(a - 2 * pts[0] + pts[1]) / 4
                f = lambda t: (1 - t) ** 2 * a + 2 * t * (1 - t) * pts[0] + t * t * pts[1]
            else:
                dev = 0.75 * max(np.linalg.norm(a - 2 * pts[0] + pts[1]), np.linalg.norm(pts[0] - 2 * pts[1] + pts[2]))
                f = lambda t: ((1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * pts[0] + 3 * t * t * (1 - t) * pts[1]
                               + t ** 3 * pts[2])
            n = max(1, int(np.ceil(np.sqrt(dev / max(tol, 1e-3)))))
            ring += [f(k / n) for k in range(1, n + 1)]
        if len(ring) >= 3:
            p = Polygon(ring)
            p = p if p.is_valid else shapely.make_valid(p)
            shape = shape.symmetric_difference(p)
    shape = shape if shape.is_valid else shapely.make_valid(shape)
    parts = [g for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon" and g.area > 1e-6]
    return unary_union(parts) if parts else None


def _fill(mask: np.ndarray, g, off=(0, 0)) -> None:
    """Pixels whose centres g covers set in mask (g in lattice px; off is mask's origin)."""
    rings = []
    for p in getattr(g, "geoms", [g]):
        rings += [p.exterior, *p.interiors]
    pts = [np.round((np.asarray(r.coords) - off - 0.5) * 16).astype(np.int32) for r in rings]
    cv2.fillPoly(mask, pts, 1, lineType=cv2.LINE_8, shift=4)


# ---------- finding words in the print ----------

@dataclass
class Word:
    text: str
    score: float                 # OCR confidence
    code: int = 0                # ink colour
    bg: int = 0                  # colour round the letters
    font: str = ""
    fit: float = 0.0             # glyphs vs ink, intersection / union
    letters: list = field(default_factory=list)   # (char, glyph polygon in working px)
    ink: np.ndarray | None = None  # (H, W) bool: the pixels erase paints over
    skipped: str = ""            # why the word stays traced
    marked: bool = False         # typed by hand (Options.words), not read
    own_font: str = ""           # ... in this font

    def info(self) -> dict:
        return {"text": self.text, "font": self.font, "fit": round(self.fit, 3), "score": round(self.score, 3),
                "skipped": self.skipped, "marked": self.marked}


def on_ground(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """rgb (the working image) with a plain colour where the print is transparent, for the text
    recognition. The texture's own colour there is hidden and often the ink's (spread out from it),
    so the letters would not show. White, black or grey: the one the ink beside it differs most from."""
    H, W = rgb.shape[:2]
    a = cv2.resize(alpha.astype(np.float32) / 255, (W, H), interpolation=cv2.INTER_LINEAR)
    clear = a < 0.5
    if not clear.any() or clear.all():
        return rgb
    rim = cv2.dilate(clear.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & (a > 0.9)
    ink = rgb[rim if rim.any() else ~clear] @ np.array([0.299, 0.587, 0.114])
    ground = max((255.0, 0.0, 128.0), key=lambda g: np.percentile(np.abs(ink - g), 10))
    a = a[..., None]
    return np.clip(np.round(rgb * a + ground * (1 - a)), 0, 255).astype(np.uint8)


_ocr_cache: OrderedDict = OrderedDict()


def _ocr(rgb: np.ndarray):
    from . import ocr
    key = (rgb.shape, hash(rgb.tobytes()))
    if key not in _ocr_cache:
        _ocr_cache[key] = ocr.read(rgb)
        while len(_ocr_cache) > 16:
            _ocr_cache.popitem(last=False)
    return _ocr_cache[key]


def _marks(chars: str) -> int:
    """How many separate small marks the letters of chars have: the dot of an i, j, ! or ?, an
    accent, the two dots of an umlaut."""
    import unicodedata
    n = 0
    for ch in chars:
        if ch in "ijï!?;:":
            n += 2 if ch in "ï:" else 1
        for m in unicodedata.normalize("NFD", ch)[1:]:
            n += 2 if m == "̈" else 1  # a diaeresis is two dots
    return n


def _letter_boxes(lab, objs, rect, chars, reach):
    """The letters' boxes [y0, y1, x0, x1], left to right, each with the label ids of its ink,
    from the ink blobs centred in rect (x0, y0, x1, y1). A short blob over a taller one (the dot
    on an i) joins it, but only as many as the letters have marks: other small shapes over the
    letters (a decoration, releases issue #25) are no letter's and stay traced. While letters are missing, the widest blob for its height is cut at its
    thinnest column (letters that touch). A blob with next to no ink in rect (a frame round the
    word) is no letter. None when a letter's blob reaches further than reach px out of rect:
    the word runs into a frame or another shape."""
    x0, y0, x1, y1 = rect
    n_chars, marks = len(chars), _marks(chars)
    blobs = []
    for i, s in enumerate(objs):
        if s is None:
            continue
        cy, cx = (s[0].start + s[0].stop) / 2, (s[1].start + s[1].stop) / 2
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            continue
        b = [s[0].start, s[0].stop, s[1].start, s[1].stop]
        if (b[1] - b[0]) * (b[3] - b[2]) <= 30 and (b[1] - b[0]) < 0.15 * (y1 - y0):
            continue
        if b[0] < y0 - reach or b[1] > y1 + reach or b[2] < x0 - reach or b[3] > x1 + reach:
            # a frame round a one-line word is centred on it too, but has (next to) no ink in
            # the word (releases #28): not a letter, traced as usual
            inside = (lab[max(y0, 0):y1, max(x0, 0):x1] == i + 1).sum()
            if inside < 0.02 * (y1 - y0) ** 2:
                continue
            return None
        blobs.append((b, [i + 1]))
    if not blobs:
        return []
    tall = max(b[1] - b[0] for b, _ in blobs)
    big = [t for t in blobs if t[0][1] - t[0][0] >= 0.45 * tall]
    joins = []  # (how much of it lies over the letter, short blob, the letter)
    for b, ids in [t for t in blobs if t[0][1] - t[0][0] < 0.45 * tall]:
        over = [(min(b[3], o[0][3]) - max(b[2], o[0][2]), o) for o in big]
        ov, host = max(over, key=lambda t: t[0]) if over else (0, None)
        if host is not None and ov >= 0.5 * (b[3] - b[2]):
            joins.append((ov / max(b[3] - b[2], 1), (b, ids), host))
        else:
            big.append((b, ids))
    rest = len(joins) - marks  # more marks than the letters have: the smallest ones go (not letters)
    if rest > 0:
        joins.sort(key=lambda t: (t[1][0][1] - t[1][0][0]) * (t[1][0][3] - t[1][0][2]))
        joins = joins[rest:]
    for _, (b, ids), host in joins:
        hb = host[0]
        hb[:] = [min(hb[0], b[0]), max(hb[1], b[1]), min(hb[2], b[2]), max(hb[3], b[3])]
        host[1].extend(ids)
    out = sorted(big, key=lambda t: t[0][2])
    while 0 < len(out) < n_chars:
        best = None  # the thinnest column, for its blob's height, away from the blob's sides
        for k, ((a, bb, c, d), ids) in enumerate(out):
            lo, hi = int(0.2 * (d - c)), int(0.8 * (d - c))
            if hi <= lo:
                continue
            cols = np.isin(lab[a:bb, c:d], ids).sum(0)[lo:hi] / (bb - a)
            j = int(np.argmin(cols))
            if best is None or cols[j] < best[0]:
                best = (cols[j], k, c + lo + j)
        if best is None:
            break
        _, k, m = best
        (a, bb, c, d), ids = out[k]
        out[k:k + 1] = [(_tighten([a, bb, c, m], ids, lab), ids), (_tighten([a, bb, m, d], ids, lab), ids)]
    return out


def _tighten(b, ids, lab):
    """A box shrunk to the ink inside it (one of two touching letters)."""
    a, bb, c, d = b
    ys, xs = np.nonzero(np.isin(lab[a:bb, c:d], ids))
    if not len(ys):
        return b
    return [a + ys.min(), a + ys.max() + 1, c + xs.min(), c + xs.max() + 1]


def _fits(path: str, chars: str, boxes, sub: np.ndarray, off, tol: float):
    """(intersection, union, glyphs) of chars in the font at path set into boxes vs the ink sub
    (origin off), or None when the font lacks one of them."""
    gl, layer = [], np.zeros(sub.shape, np.uint8)
    for ch, (b, _) in zip(chars, boxes):
        g = glyph(path, ch, (b[2], b[0], b[3], b[1]), tol)
        if g is None:
            return None
        gl.append((ch, g))
        _fill(layer, g, off)
    lay = layer.astype(bool)
    return int((lay & sub).sum()), int((lay | sub).sum()), gl


def find_words(rgb: np.ndarray, codes: np.ndarray, tol: float, font: str = "",
               marked: list = (), read: bool = True) -> list[Word]:
    """Words in rgb (the working image) with their glyphs fitted to the ink in codes (same size).
    One font for them all: the one that covers all their ink best (a print's text is
    usually set in one), unless a word lacks its letters.
    marked: words typed by hand, (text, (x0, y0, x1, y1) round its letters, font or "" for the best
    one). They get their letters however well those fit, and stand in for what is read there.
    read: read the other words too (text recognition)."""
    H, W = codes.shape

    def named(font: str) -> dict[str, str]:
        if not font:
            return installed()
        path = installed().get(font) or all_fonts(wait=True).get(font)
        return {font: path} if path else {}
    words, trials = [], []
    labelled: dict[int, tuple] = {}
    todo = []
    for text, (x0, y0, x1, y1), own in marked:
        m = 2 + 0.03 * (y1 - y0)  # the colour round the letters is read along the box's sides
        todo.append((Word(text, 1.0, marked=True, own_font=own),
                     np.float32([[x0 - m, y0 - m], [x1 + m, y0 - m], [x1 + m, y1 + m], [x0 - m, y1 + m]])))
    if read:
        try:
            for corners, text, score in _ocr(rgb):
                c = corners.mean(0)
                if not any(b[0, 0] <= c[0] <= b[2, 0] and b[0, 1] <= c[1] <= b[2, 1]
                           or corners[:, 0].min() <= b[:, 0].mean() <= corners[:, 0].max()
                           and corners[:, 1].min() <= b[:, 1].mean() <= corners[:, 1].max()
                           for w, b in todo if w.marked):
                    todo.append((Word(text, score), corners))
        except Exception as e:  # no onnxruntime, or the models could not be fetched: say so, trace as usual
            words.append(Word("", 0.0, skipped=f"text recognition failed: {e}"))
    for w, corners in todo:
        words.append(w)
        text = w.text
        own = w.own_font if w.marked else font
        fonts = named(own)
        if not fonts:
            w.skipped = "font not installed" if own else "no fonts found"
            continue
        top = corners[1] - corners[0]
        if abs(np.degrees(np.arctan2(top[1], top[0]))) > MAX_SLANT:
            w.skipped = "slanted"
            continue
        x0, y0 = np.floor(corners.min(0)).astype(int)
        x1, y1 = np.ceil(corners.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        chars = text.replace(" ", "")
        region = codes[y0:y1, x0:x1]
        rim = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
        vals, counts = np.unique(rim, return_counts=True)
        w.bg = int(vals[counts.argmax()])
        inner = region[region != w.bg]
        if not inner.size:
            w.skipped = "no ink"
            continue
        vals, counts = np.unique(inner, return_counts=True)
        w.code = int(vals[counts.argmax()])
        if w.code not in labelled:
            lab, _ = ndimage.label(codes == w.code)
            labelled[w.code] = (lab, ndimage.find_objects(lab))
        lab, objs = labelled[w.code]
        boxes = _letter_boxes(lab, objs, (x0, y0, x1, y1), chars, reach=0.3 * (y1 - y0))
        if boxes is None or len(boxes) != len(chars):
            w.skipped = "letters run into other shapes" if boxes is None else f"{len(boxes)} shapes for {len(chars)} letters"
            continue
        ink = np.isin(lab, sorted({i for _, ids in boxes for i in ids}))
        a, bb = min(b[0] for b, _ in boxes), max(b[1] for b, _ in boxes)
        c, d = min(b[2] for b, _ in boxes), max(b[3] for b, _ in boxes)
        got = {name: _fits(path, chars, boxes, ink[a:bb, c:d], (c, a), max(tol, 0.5)) for name, path in fonts.items()}
        got = {k: v for k, v in got.items() if v is not None}
        if not got:
            w.skipped = "no font has these letters"
            continue
        w.ink = ink
        trials.append((w, got))
    if trials:
        total: dict[str, list[int]] = {}
        for w, got in [t for t in trials if not t[0].own_font] or trials:
            for name, (i, u, _) in got.items():
                t = total.setdefault(name, [0, 0, 0])
                t[0] += i; t[1] += u; t[2] += 1
        # fonts that have every word's letters first, then by coverage
        best = max(total, key=lambda n: (total[n][2], total[n][0] / max(total[n][1], 1)))
        for w, got in trials:
            name = best if best in got else max(got, key=lambda n: got[n][0] / max(got[n][1], 1))
            i, u, gl = got[name]
            w.font, w.fit = name, i / max(u, 1)
            if w.fit < MIN_FIT and not w.marked:
                w.skipped = "no font fits"
                w.ink = None
                continue
            w.letters = gl
    return words


def erase(codes: np.ndarray, words: list[Word]) -> np.ndarray:
    """codes with each fitted word's ink in the colour round it."""
    codes = codes.copy()
    for w in words:
        if w.letters:
            codes[w.ink] = w.bg
    return codes


# ---------- the glyphs over the traced regions ----------

def _parts(g) -> list[Polygon]:
    return [x for x in getattr(g, "geoms", [g]) if x.geom_type == "Polygon" and x.area > 1e-9]


def overlay(polys: list, region_codes, words: list[Word], W: int, H: int) -> tuple[list[Polygon], np.ndarray]:
    """The regions (polys, texture working px) with the fitted glyphs on top, as one planar
    partition: (polygons, codes), every shared edge with the same vertices on both sides."""
    frame = box(0, 0, W, H)
    glyphs = [(g.intersection(frame), w.code) for w in words for _, g in w.letters]
    G = unary_union([g for g, _ in glyphs])
    src = []
    for p, c in zip(polys, region_codes):
        if p is None:
            continue
        src += [(x, int(c)) for x in _parts(p.difference(G) if p.intersects(G) else p)]
    src += [(x, c) for g, c in glyphs for x in _parts(g)]
    faces = [f for f in polygonize(unary_union([x.boundary for x, _ in src])) if f.area > 1e-9]
    tree = shapely.STRtree([x for x, _ in src])
    out, codes = [], []
    for f in faces:
        pt = f.representative_point()
        hit = [i for i in tree.query(pt, predicate="intersects")]
        if not hit:
            continue
        i = max(hit, key=lambda i: src[i][0].intersection(f).area if len(hit) > 1 else 0)
        out.append(f)
        codes.append(src[i][1])
    return out, np.asarray(codes, np.int32)


def vectors(polys: list[Polygon], region_codes, W: int, H: int) -> dict:
    """build_mesh's vectors for a planar partition: each border between two regions (or a region
    and the outside) once, as a chain between junctions."""
    lines = linemerge(unary_union([p.boundary for p in polys]))
    lines = list(getattr(lines, "geoms", [lines]))
    ends: dict[tuple, int] = {}
    for ln in lines:
        c = ln.coords
        for q in (c[0], c[-1]):
            ends[q] = ends.get(q, 0) + 1
    tree = shapely.STRtree(polys)

    def owner(q) -> int:
        hit = tree.query(Point(q), predicate="intersects")
        return int(hit[0]) if len(hit) else OUTSIDE
    chains = []
    for ln in lines:
        pts = np.asarray(ln.coords, float)
        d = pts[1] - pts[0]
        L = float(np.hypot(*d))
        if L < 1e-12:
            continue
        m, n = (pts[0] + pts[1]) / 2, np.array([d[1], -d[0]]) / L  # left of the walk, y down
        eps = min(1e-3, L / 4)
        left, right = owner(m + eps * n), owner(m - eps * n)
        if left == right:
            continue
        closed = bool(np.allclose(pts[0], pts[-1])) and ends.get(tuple(pts[0]), 0) == 2
        chains.append({"pts": pts.tolist(), "left": left, "right": right, "closed": closed})
    return {"regions": len(polys), "codes": [int(c) for c in region_codes], "chains": chains}
