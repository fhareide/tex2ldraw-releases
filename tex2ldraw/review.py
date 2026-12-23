"""Review mode: a patterned part on the Parts Tracker checked against LEGO's own part.

The Parts Tracker's unofficial parts are the ones library.py already reads (ldrawunf.zip, the
"unofficial_dir" setting). Their patterned parts are listed from there (tracker_parts); the one
opened is read again from library.ldraw.org, with the unofficial files it needs, so a file
resubmitted today is the one reviewed (fresh_files).

LEGO's own part is found through the numbers the part's author put in its header
("0 !KEYWORDS Rebrickable 3626cpr1234, BrickLink 3626cpb1234"): Rebrickable's free element
list ties the part to its elements, and the Builder app index ties an element to its mould
and its decoration (find_original). With a Rebrickable key a part that only names its
BrickLink number is found too. The user can name the original instead (set_original).

The mould and the print's textures are fetched into a cache of their own (cache_dir), never
into the Library; files the Library already has are used from there. The mould is fitted to
the tracker part like any other original (fit), so both lie in the tracker part's frame.

Two checks, both with a tolerance so that a line a hair off is nobody's business:

- face_check: the part's own faces: where two lie on each other deeper than the tolerance
  (overlaps), and slits between faces that should meet, wider than the tolerance (gaps);
- print_diff: the tracker part's colours against LEGO's texture, in the texture's own space:
  only where a colour of one has no counterpart in the other within the tolerance.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import builder_app, config, geomdump, lego, library, net, progress, rebrickable
from .ldraw_lib import STUD_RE, Flat, flatten_text
from .lego_parts import rev_name

TRACKER = "https://library.ldraw.org"
FILE_URL = TRACKER + "/library/unofficial/{rel}"      # a file as the tracker has it now
PAGE_URL = TRACKER + "/parts/unofficial/parts/{name}.dat"  # its page: status, votes, history
BRICKLINK_PAGE = "https://www.bricklink.com/v2/catalog/catalogitem.page?P={part}"
FRESH_MAX_AGE = 15 * 60      # seconds a part read from the tracker is used before it is read again
FRESH_MAX_FILES = 60         # files of one part read from the tracker, at most
FACTS_MAX_AGE = 7 * 24 * 3600
TOLERANCE = 0.05             # LDU: overlaps and gaps under this are left alone
MAX_GAP = 0.5                # LDU: wider than this between two edges is an opening, not a slit
PLANE = 0.05                 # LDU: faces this far apart or less lie on each other
DIFF_TOLERANCE = 2.0         # LDU: a difference from LEGO's print narrower than this is left alone
DIFF_SIZE = 384              # px: the print is compared at this size (its longer side)
SURFACE_REACH = 1.5          # LDU: how far the tracker part may be from LEGO's surface and still be compared
VEIL = (140, 140, 140, 199)  # what does not differ is greyed with this (RGBA), so the differences keep their colours


def cache_dir() -> str:
    """Everything Review fetches: LEGO's moulds and textures, the tracker's files, Rebrickable's facts."""
    return os.path.join(os.path.dirname(config.config_path()), "review")


def _cache(*parts: str) -> str:
    p = os.path.join(cache_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# -- the tracker's patterned parts -------------------------------------------------------------
@dataclass(frozen=True)
class TrackerPart:
    name: str                 # "3626cp01", without .dat
    title: str
    kind: str                 # "part", "shortcut", "alias", ...: the !LDRAW_ORG type, without "Unofficial_"
    author: str = ""
    rebrickable: str = ""     # the numbers its keywords name
    bricklink: str = ""
    sets: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    history: tuple[str, ...] = ()
    category: str = ""        # its !CATEGORY line, "" when it has none (the title's first word counts then)

    @property
    def assembly(self) -> bool:
        """Several moulds put together (a torso with arms and hands): not reviewed yet."""
        return self.kind == "shortcut"


_NUMBER = r"([A-Za-z0-9_.-]+)"
_RB_RE = re.compile(r"^Rebrickable\s+" + _NUMBER + "$", re.I)
_BL_RE = re.compile(r"^Brick\s?link\s+" + _NUMBER + "$", re.I)
_SET_RE = re.compile(r"^Set\s+(\d{3,7})(?:-\d+)?$", re.I)


def read_header(text: str, name: str = "") -> TrackerPart:
    """A part file's header: title, author, type, and what its keywords say."""
    title, author, kind, category, keywords, history = "", "", "", "", [], []
    for i, line in enumerate(text.splitlines()):
        t = line.strip()
        if i == 0:
            title = " ".join(t.removeprefix("0").split())
            continue
        if t[:1] in tuple("12345") or i > 200:
            break
        w = t.split(None, 2)
        if len(w) < 2 or w[0] != "0":
            continue
        rest = w[2].strip() if len(w) > 2 else ""
        if w[1] == "Name:" and not name:
            name = rest.removesuffix(".dat")
        elif w[1] == "Author:":
            author = rest
        elif w[1] == "!LDRAW_ORG":
            kind = rest.split(" UPDATE")[0].split(" ORIGINAL")[0].strip()
        elif w[1] == "!CATEGORY":
            category = " ".join(rest.split())
        elif w[1] == "!KEYWORDS":
            keywords += [k.strip() for k in rest.split(",") if k.strip()]
        elif w[1] == "!HISTORY":
            history.append(rest)
    first = lambda rx: next((m.group(1) for k in keywords if (m := rx.match(k))), "")  # noqa: E731
    kind = kind.removeprefix("Unofficial_").replace("_", " ").lower()
    return TrackerPart(name, title, kind or "part", author, first(_RB_RE), first(_BL_RE),
                       tuple(dict.fromkeys(m.group(1) for k in keywords if (m := _SET_RE.match(k)))),
                       tuple(keywords), tuple(history), category)


def patterned(title: str) -> bool:
    """A title LDraw gives a printed part: "... Pattern", not a moved or obsolete stub or a sticker."""
    return "Pattern" in title and not title.startswith("~") and "Sticker" not in title


def _unofficial() -> tuple:
    return tuple(s for s in library.sources() if s.unofficial)


def tracker_parts() -> dict[str, TrackerPart]:
    """Every patterned part in the unofficial parts, by name (lower case)."""
    return _tracker_parts(tuple((s, s.stamp()) for s in _unofficial()))


@lru_cache(maxsize=2)
def _tracker_parts(key: tuple) -> dict[str, TrackerPart]:
    out: dict[str, TrackerPart] = {}
    for src, _stamp in key:
        for f in src.listdir("parts"):
            n = f[:-4].lower()
            if not f.lower().endswith(".dat") or n in out:
                continue
            path = src.find(os.path.join("parts", f))
            try:
                text = library.read_text(path) if path else ""
            except OSError:
                continue
            if patterned(text.split("\n", 1)[0]):
                out[n] = read_header(text, f[:-4])
    return dict(sorted(out.items()))


def downloaded() -> dict:
    """Where the unofficial parts come from and how old they are, for the list's heading."""
    src = _unofficial()
    stamp = max((s.stamp() for s in src), default=0.0)
    return {"sources": [s.label() for s in src], "stamp": stamp,
            "date": time.strftime("%d %b %Y", time.localtime(stamp)) if stamp else ""}


# -- LEGO's own part for a tracker part ---------------------------------------------------------
@dataclass
class Mould:
    design: str
    revision: str = ""
    material: str = ""
    textures: list = field(default_factory=list)  # [(texture, revision, surface), ...]


@dataclass
class Original:
    part: str = ""            # the Rebrickable part
    element: str = ""
    decoration: str = ""
    decoration_rev: str = ""
    moulds: list = field(default_factory=list)  # the moulds that carry the print: the fit takes the one that is this part
    how: str = ""             # how it was found, in a few words
    elements: tuple = ()      # every element of the part (each colour)
    reason: str = ""          # why there is none

    @property
    def found(self) -> bool:
        return bool(self.moulds)


def _overrides_path() -> str:
    return os.path.join(cache_dir(), "originals.json")


_over_lock = threading.Lock()


def overrides() -> dict:
    try:
        with open(_overrides_path(), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def set_original(name: str, element: str = "", design: str = "", decoration: str = "") -> dict | None:
    """Name the original of a tracker part by hand: an element number, or a mould (design) and a
    decoration, each as the Builder app numbers them ("id" or "id;revision"). Nothing given:
    back to the one found by itself."""
    element, design, decoration = (str(x or "").strip() for x in (element, design, decoration))
    for label, v in (("element", element), ("design", design), ("decoration", decoration)):
        if v and not re.fullmatch(r"\d{1,9}(;[A-Za-z]{1,2})?", v):
            raise ValueError(f"{v!r} is not a {label} number")
    if element and element not in builder_app.indexed_elements():
        raise ValueError(f"Element {element} is in no set of the Builder app's part index")
    if bool(design) != bool(decoration) and not element:
        raise ValueError("Give both the mould's design number and the decoration number, or an element number")
    with _over_lock:
        d = overrides()
        entry = {"element": element} if element else {"design": design, "decoration": decoration} if design else None
        if entry:
            d[name.lower()] = entry
        else:
            d.pop(name.lower(), None)
        os.makedirs(cache_dir(), exist_ok=True)
        tmp = _overrides_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, sort_keys=True)
        os.replace(tmp, _overrides_path())
    _keep_turn(name.lower(), None)  # it was the other original's
    return entry


def _catalog_stamp() -> int:
    return int(time.time() // builder_app.CATALOG_MAX_AGE)


def _part_elements(part: str) -> tuple[str, ...]:
    """The elements Rebrickable lists for a part (one per colour), () offline."""
    try:
        return builder_app._elements_by_part(_catalog_stamp()).get(part, ())
    except Exception:  # noqa: BLE001 - offline: no element list
        return ()


def _bricklink_part(bl: str) -> str:
    """The Rebrickable part a BrickLink number is, "" when not connected or unknown. Asked once
    and kept (review/bricklink.json): Rebrickable's free lists carry no BrickLink numbers."""
    if not bl or not rebrickable.connected():
        return ""
    path = _cache("bricklink.json")
    with _over_lock:
        try:
            with open(path, encoding="utf-8") as f:
                known = json.load(f)
        except (OSError, ValueError):
            known = {}
    e = known.get(bl)
    if e and time.time() - e.get("t", 0) < (FACTS_MAX_AGE * 4 if e.get("part") else FACTS_MAX_AGE):
        return e.get("part", "")
    try:
        res = rebrickable._request("/lego/parts/", {"bricklink_id": bl}).get("results") or []
    except Exception as ex:  # noqa: BLE001 - offline or a refused key: found another day
        print(f"Rebrickable lookup of BrickLink {bl} failed: {ex}")
        return ""
    known[bl] = {"part": res[0]["part_num"] if res else "", "t": time.time()}
    with _over_lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(known, f, separators=(",", ":"), sort_keys=True)
    return known[bl]["part"]


def rebrickable_part(tp: TrackerPart, ask: bool = False) -> tuple[str, str]:
    """(the Rebrickable part of a tracker part, how it is known): its Rebrickable keyword, a
    Rebrickable part of the same name, or (ask, and a key connected) its BrickLink number."""
    if tp.rebrickable:
        return tp.rebrickable, f"its keyword Rebrickable {tp.rebrickable}"
    if tp.name in builder_app.part_names():
        return tp.name, f"Rebrickable's part of the same name, {tp.name}"
    if ask and tp.bricklink and (p := _bricklink_part(tp.bricklink)):
        return p, f"its keyword BrickLink {tp.bricklink}, which Rebrickable has as {p}"
    return "", ""


def _moulds(el: builder_app.Element) -> list[Mould]:
    return [Mould(p.design, p.revision, p.material, list(p.decoration)) for p in el.parts if p.decoration]


def find_original(tp: TrackerPart, ask: bool = False) -> Original:
    """LEGO's own part for a tracker part: the user's choice, else through its numbers.
    ask: may ask Rebrickable (a BrickLink number, with a key); the list does not."""
    indexed = builder_app.indexed_elements()
    ov = overrides().get(tp.name.lower())
    if ov and ov.get("element"):
        ie = indexed.get(ov["element"])
        if ie is None:
            return Original(element=ov["element"], reason=f"Element {ov['element']} is in no set of the Builder app's part index")
        el = ie.el
        part = (builder_app.catalog().elements.get(el.element) or {}).get("part", "")
        return Original(part, el.element, el.decoration, el.decoration_rev, _moulds(el), "picked by hand",
                        _part_elements(part) or (el.element,),
                        "" if _moulds(el) else f"LEGO's model of element {el.element} carries no print")
    if ov and ov.get("design"):
        design, rev = builder_app.split_rev(ov["design"])
        deco, deco_rev = builder_app.split_rev(ov["decoration"])
        return Original(rebrickable_part(tp)[0], "", deco, deco_rev, [Mould(design, rev)], "picked by hand")
    part, how = rebrickable_part(tp, ask)
    if not part:
        why = ("Its header names no Rebrickable part" + (
            f"; with a Rebrickable key (Settings) its BrickLink number {tp.bricklink} can be looked up"
            if tp.bricklink and not rebrickable.connected() else ""))
        return Original(reason=why)
    elements = _part_elements(part)
    hits = [indexed[e].el for e in elements if e in indexed]
    printed = [el for el in hits if _moulds(el)]
    if not printed:
        why = (f"Rebrickable lists no element for {part}" if not elements
               else f"No set with 3D instructions in the Builder app has {part}" if not hits
               else f"LEGO's model of {part} (element {hits[0].element}) carries no print")
        return Original(part, how=how, elements=elements, reason=why)
    el = printed[0]
    return Original(part, el.element, el.decoration, el.decoration_rev, _moulds(el), how, elements)


_rows: dict = {}


def list_rows() -> list[dict]:
    """Every patterned tracker part for the list: {name, title, kind, author, rebrickable,
    bricklink, assembly, original: "hand" | "found" | ""}. Without the network, and worked out
    once until the unofficial parts, the catalogue, the part index or the user's choices change."""
    try:
        picked = os.path.getmtime(_overrides_path())
    except OSError:
        picked = 0.0
    key = (tuple((s, s.stamp()) for s in _unofficial()), _catalog_stamp(), builder_app._index_stamp(), picked)
    if _rows.get("key") == key:
        return _rows["rows"]
    ov, indexed = overrides(), builder_app.indexed_elements()
    rows = []
    for tp in tracker_parts().values():
        state, element = "", ""
        if tp.name.lower() in ov:
            state = "hand"
            element = str((ov[tp.name.lower()] or {}).get("element") or "") if isinstance(ov[tp.name.lower()], dict) else ""
        elif not tp.assembly:
            part = rebrickable_part(tp)[0]
            element = next((e for e in _part_elements(part) if e in indexed and _moulds(indexed[e].el)), "") if part else ""
            if element:
                state = "found"
        rows.append({"name": tp.name, "title": tp.title, "kind": tp.kind, "author": tp.author,
                     "rebrickable": tp.rebrickable, "bricklink": tp.bricklink, "assembly": tp.assembly,
                     "original": state, "element": element, "words": " ".join([tp.name, tp.title, tp.author, *tp.keywords]).lower()})
    _rows.update(key=key, rows=rows)
    return rows


# -- the tracker's file as it is now ------------------------------------------------------------
def _ref_rels(ref: str) -> list[str]:
    """Where a subfile a part names may be in the unofficial files: "s\\x.dat" -> parts/s/x.dat,
    "48\\x.dat" -> p/48/x.dat, "x.dat" -> parts/x.dat or p/x.dat."""
    ref = ref.replace("\\", "/").strip().lower()
    if not re.fullmatch(r"[\w.-]+(/[\w.-]+)?", ref):
        return []
    if ref.startswith("s/"):
        return ["parts/" + ref]
    if "/" in ref:
        return ["p/" + ref]
    return ["parts/" + ref, "p/" + ref]


def _unofficial_rel(ref: str) -> str | None:
    """The place of a subfile in the unofficial files this computer has, None when they lack it."""
    for rel in _ref_rels(ref):
        if any(s.find(rel) for s in _unofficial()):
            return rel
    return None


def _refs(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        w = line.split(None, 14)
        if len(w) == 15 and w[0] == "1":
            out.append(w[14].strip())
    return list(dict.fromkeys(out))


def fresh_files(name: str, get=None, again: bool = False) -> tuple[str, str]:
    """(the part's text, the folder holding it and its unofficial subfiles) as the Parts Tracker
    has them now. Read again when older than FRESH_MAX_AGE or than the unofficial parts on this
    computer, or when asked to (again: a correction was just submitted; releases #62). Only files the unofficial parts have (or nothing has) are asked for: an official
    file is never requested. Raises OSError when the tracker can't be reached."""
    get = get or net.get
    name = name.lower()
    if not re.fullmatch(r"[\w.-]+", name):
        raise ValueError(f"bad part name {name!r}")
    root = os.path.join(cache_dir(), "tracker", name)
    main = os.path.join(root, "parts", name + ".dat")
    newest = max((s.stamp() for s in _unofficial()), default=0.0)
    if not again and os.path.isfile(main) and time.time() - os.path.getmtime(main) < FRESH_MAX_AGE and os.path.getmtime(main) >= newest:
        with open(main, encoding="utf-8", errors="replace") as f:
            return f.read(), root
    tmp = root + ".new"
    shutil.rmtree(tmp, ignore_errors=True)

    def fetch(rel: str) -> str | None:
        data = get(FILE_URL.format(rel=urllib.parse.quote(rel)))
        if not data or data.lstrip()[:1] == b"<":  # an HTML page: no such file
            return None
        p = os.path.join(tmp, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
        return data.decode("utf-8", errors="replace")
    try:
        text = fetch(f"parts/{name}.dat")
        if text is None:
            raise FileNotFoundError(f"{name}.dat is not on the Parts Tracker (any more)")
        todo, seen = _refs(text), set()
        while todo and len(seen) < FRESH_MAX_FILES:
            ref = todo.pop(0)
            if ref.lower() in seen:
                continue
            seen.add(ref.lower())
            rel = _unofficial_rel(ref)
            rels = [rel] if rel else [] if library.find(ref) else _ref_rels(ref)  # new since the download: ask
            for r in rels:
                try:
                    sub = fetch(r)
                except OSError:
                    sub = None
                if sub is not None:
                    todo += _refs(sub)
                    break
        shutil.rmtree(root, ignore_errors=True)
        os.replace(tmp, root)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return text, root


def changed_files(root: str) -> list[str]:
    """The files of a part read from the tracker (fresh_files' folder) that differ from the
    unofficial parts on this computer, or that those lack: "parts/s/3626cs01.dat"."""
    out = []
    for folder, _dirs, files in os.walk(root):
        for f in files:
            rel = os.path.relpath(os.path.join(folder, f), root).replace(os.sep, "/")
            have = next((p for s in _unofficial() if (p := s.find(rel))), None)
            with open(os.path.join(folder, f), encoding="utf-8", errors="replace") as fh:
                if have is None or _body(library.read_text(have)) != _body(fh.read()):
                    out.append(rel)
    return sorted(out)


def local_text(name: str) -> str:
    """The part's text from the unofficial parts on this computer."""
    for s in _unofficial():
        p = s.find(f"parts/{name.lower()}.dat")
        if p:
            return library.read_text(p)
    raise FileNotFoundError(f"{name}.dat is not in the unofficial parts")


# -- LEGO's mould and textures, into the review cache -------------------------------------------
def mould_obj(design: str, revision: str = "") -> str:
    """The mould's OBJ: the review cache's, else the Library's when that one is the Builder app's
    with both UV sets, else fetched into the review cache. An OBJ from elsewhere (an older dump
    through Blender) has one UV set only, and a print that goes by the second (a head painted
    all round, 105708) lands in the wrong place with it; such a one is used only when LEGO's
    can't be fetched."""
    have = geomdump.obj_path(design, os.path.join(cache_dir(), "GeomDump"))
    if have and _of_revision(have, revision):
        return have
    library = geomdump.obj_path(design)
    if library and _both_uv_sets(library) and _of_revision(library, revision):
        return library
    own = rev_name(design, revision) if have or library and _both_uv_sets(library) else design
    if own != design and (at := geomdump.obj_path(own, os.path.join(cache_dir(), "GeomDump"))):
        return at  # a revision the mould's OBJ is not of: a print is laid out for its own
    try:
        revision = revision or builder_app.latest_revision("Bricks", design)
        brick = lego.brick(design, revision, _cache("bundles", f"bricks_{design}_{revision}.bundle"))
    except Exception:  # noqa: BLE001 - offline or gone: the Library's is better than none
        if have or library:
            return have or library
        raise
    path = os.path.join(cache_dir(), "GeomDump", "OBJ", f"{own}.obj")
    builder_app.write_once(path, builder_app.obj_text(brick), True)
    return path


def _of_revision(path: str, revision: str) -> bool:
    """Whether an OBJ is of the revision asked for, or of any when none is or the OBJ does not say."""
    with open(path, encoding="utf-8", errors="replace") as f:
        m = re.match(r"# \w+;(\w+) from the LEGO Builder app", f.readline())
    return not revision or not m or m.group(1) == revision


def _both_uv_sets(path: str) -> bool:
    """Whether an OBJ is the Builder app's own, written with the second UV set kept."""
    builder_app.upgrade_obj(path)
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return builder_app.OBJ_UV1 in f.readline()
    except OSError:
        return False


def texture_path(name: str) -> str | None:
    """A print's texture by file name: the Library's, else the review cache's."""
    from .autoparts import _texture_path
    name = os.path.basename(name)
    p = os.path.join(cache_dir(), "textures", name)
    return _texture_path(name) or (p if os.path.isfile(p) else None)


def decoration_textures(deco: str, revision: str = "") -> list[str]:
    """The file names of a decoration's textures, fetched into the review cache when the
    Library lacks them."""
    folder = os.path.join(cache_dir(), "textures")
    listing = _cache("decorations", f"{deco}.json")
    try:
        with open(listing, encoding="utf-8") as f:
            names = json.load(f)
        if all(texture_path(n) for n in names):
            return names
    except (OSError, ValueError):
        pass
    revision = revision or builder_app.latest_revision("Decorations", deco)
    names = []
    for tex, png in lego.decoration(deco, revision, _cache("bundles", f"decorations_{deco}_{revision}.bundle")).items():
        names.append(tex + ".png")
        if not texture_path(tex + ".png"):
            builder_app.write_once(os.path.join(folder, tex + ".png"), png, True)
    with open(listing, "w", encoding="utf-8") as f:
        json.dump(sorted(names), f)
    return sorted(names)


# -- the fit ------------------------------------------------------------------------------------
def _from_the_edges(sample: np.ndarray, target: geomdump.FaceMesh, ld: np.ndarray, res: float):
    """(offset, residual) of a mould fitted from the sides of the tracker part's box, None when no
    start is clearly better than res. A part with more on it than the mould (a torso with arms and
    hands, issue #70) has its middle elsewhere, so the fit from there slides to a wrong place."""
    import itertools

    from scipy.spatial import cKDTree
    (a0, a1), (b0, b1) = (ld.min(0), ld.max(0)), (sample.min(0), sample.max(0))
    if np.all(a1 - a0 <= b1 - b0 + 1):  # nothing more on it
        return None
    small = _split(target.tris, np.zeros(len(target.tris)), 1.5)[0]
    cloud, index = cKDTree(small.mean(1)), geomdump._TriIndex(small)
    # the mean, no point counting more than reach: the median does not see the few faces that tell up from down
    rough = lambda t, reach: float(np.minimum(cloud.query(sample + t, distance_upper_bound=reach)[0], reach).mean())  # noqa: E731
    exact = lambda t, reach: float(np.minimum(np.sqrt(index.nearest(sample + t)[1]), reach).mean())  # noqa: E731

    def settle(t, steps, reach, off=rough):
        at, moves = off(t, reach), np.vstack([np.eye(3), -np.eye(3)])
        for step in steps:
            moved = True
            while moved:
                moved = False
                for move in moves * step:
                    if (now := off(t + move, reach)) < at - 1e-6:
                        t, at, moved = t + move, now, True
        return t, at
    sides = [sorted({round(float(v), 2) for v in (a0[i] - b0[i], (a0[i] + a1[i] - b0[i] - b1[i]) / 2, a1[i] - b1[i])}) for i in range(3)]
    tried = sorted((settle(np.array(start), (4.0, 2.0, 1.0), 6.0) for start in itertools.product(*sides)), key=lambda x: x[1])
    t, _ = min((settle(t, (1.0, 0.5), 2.0) for t, _ in tried[:3]), key=lambda x: x[1])
    t, _ = settle(t, (0.5, 0.2, 0.05), 2.0, exact)
    got = geomdump._residual(sample, target, t)
    return (t, got) if got < 0.7 * res else None


def fit(objs: dict, target_tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(R, t, residual LDU) moving an OBJ's objects onto a part's triangles (p @ R.T + t), found
    as geomdump fits an original to a library part: by its plain shell, the offset first, then
    other starts and other ways of standing the part where that fits badly."""
    plain = ([m.tris for k, m in objs.items() if not k.startswith("VME_") and k != "Studs"]
             or [m.tris for m in objs.values()])
    shell = np.concatenate(plain).reshape(-1, 3)
    target = geomdump.FaceMesh(target_tris, np.zeros((len(target_tris), 3, 2)))
    ld = target_tris.reshape(-1, 3)
    sample = shell[:: max(1, len(shell) // 600)]
    centre = lambda pts: (ld.min(0) + ld.max(0)) / 2 - (pts.min(0) + pts.max(0)) / 2  # noqa: E731
    with progress.share(0.0, 0.2):
        t = geomdump._icp(sample, target, centre(sample), 12)
        res = geomdump._residual(sample, target, t)
    R = np.eye(3)
    tris = shell.reshape(-1, 3, 3)
    if res > 0.5 and (edge := _from_the_edges(sample, target, ld, res)):
        t, res = edge
    if res > 0.5:
        with progress.share(0.2, 0.8, "Trying other ways to line the two up"):
            res2, R2, t2 = geomdump._search(shell[:: max(1, len(shell) // 400)], target, ld)
        if res2 < 0.7 * res:
            res, R, t = res2, R2, t2
    else:
        off = geomdump._off_share(tris, target, R, t)
        if off > geomdump.OFF_SHARE:
            for q in (2, 1, 3):
                Rq = geomdump.quarter_turns((0, q, 0))
                pts = sample @ Rq.T
                tq = geomdump._icp(pts, target, centre(pts), 12)
                rq, oq = geomdump._residual(pts, target, tq), geomdump._off_share(tris, target, Rq, tq)
                if rq <= res + 0.1 and oq < 0.5 * off:
                    res, R, t, off = rq, Rq, tq, oq
    off = geomdump._off_share(tris, target, R, t)
    if res > 0.5 or off > geomdump.OFF_SHARE:
        with progress.share(0.8, 1.0):
            best = geomdump._stood(sample, tris, target, ld)
        if best is not None and best[1] <= geomdump.OFF_SHARE and (
                best[1] < 0.5 * off or (best[1] <= off and best[0] < 0.7 * res)):
            res, _, R, t = best
    return R, t, float(res)


def _coverage(image: str, uvs: np.ndarray) -> float:
    from .autoparts import print_coverage
    return print_coverage(image, uvs)


def _agreement(image: str, uvs: np.ndarray, tris: np.ndarray, flat: Flat, bases: np.ndarray | None, size: int = 96) -> float:
    """How well a print laid on a mesh by these UVs falls where the tracker part is printed:
    the printed places the two share, over those either has (0 to 1)."""
    from PIL import Image
    with Image.open(image) as im:
        ink = np.asarray(im.convert("RGBA").resize((size, size)))[..., 3] > 128
    sc = surface_colours((size, size), uvs, tris, flat, bases)
    if sc is None:
        return 0.0
    on = sc["T"] >= 0
    mine, theirs = on & (sc["T"] != 16), on & ink
    return float((mine & theirs).sum()) / max(1, int((mine | theirs).sum()))


SECOND = "@2"  # a surface's id on its second UV set
EACH = "@each"  # the whole part, each of its objects on the UV set its print fits (autoparts.uv_sets)


def _face_tail(name: str) -> str:
    """Top_1 of VME_11002654_LEG_Top_1 and of VME_11002654_2DP_Top_1: one surface, two names."""
    return re.sub(r"^VME_\d+_[A-Za-z0-9]+_", "", name).lower()


def print_surfaces(objs: dict) -> list[dict]:
    """The surfaces of a mould a print can lie on: [{id, label, keys, second}]. The whole part
    (the shell's objects, which share one layout), each print surface of the mould (VME_...),
    and either again on its second UV set where it has one."""
    from .autoparts import plain_objects
    out = []
    shell = plain_objects(list(objs)) or [k for k in objs if not k.startswith("VME_")][:1]
    for sid, label, keys in ([("shell", "The whole part", shell)] if shell else []) + [
            (k, "Its own surface " + re.sub(r"^VME_\d+_", "", k), [k]) for k in objs if k.startswith("VME_")]:
        out.append({"id": sid, "label": label, "keys": keys, "second": False})
        if any(objs[k].uvs1 is not None for k in keys):
            out.append({"id": sid + SECOND, "label": label + ", second layout", "keys": keys, "second": True})
    return out


def print_objects(design: str, textures: list[str], objs: dict, flat: Flat | None = None,
                  regions: dict | None = None, picked: dict | None = None,
                  placing: dict | None = None) -> dict[str, tuple[str, bool]]:
    """{OBJ object: (texture file, on its second UV set)} for a mould's print textures: the
    object named like the texture (2DP and LEG name the same surface: 2654's print is
    ..._2DP_Top_1, its surface ..._LEG_Top_1), else (a whole-part print) the shell's objects, on
    whichever of their UV sets puts the print on the mesh. The tracker part has the last word
    when it is given (flat, in the mould's frame; regions: region_colours): the surface whose
    print falls where the tracker part is printed, where one does so clearly better. A head
    painted all round (105708) has a first set that covers the texture as well as the second,
    and only the second is the print's.
    picked: {texture: surface id} named by hand. placing, when given, is filled with
    {texture: {"choice", "auto", "hand", "options": [{id, label, agree: 0 to 1 or None}]}}."""
    from .autoparts import face_objects, uv_sets
    out: dict[str, tuple[str, bool]] = {}
    names = list(objs)
    every = print_surfaces(objs)
    judge = flat is not None and len(flat.tris) and bool((flat.tri_colors != 16).any())
    for tex in textures:
        m = re.match(r"^\d+_\d+_(VME_\d+_.+)\.png$", tex, re.I)
        face = m.group(1) if m else tex
        image = texture_path(tex)
        spec = next((s for _f, s in face_objects(design, {face: tex}, names)), "")
        if "+" in spec or not spec.startswith("VME_"):  # no surface of that name: one named alike?
            alike = [n for n in names if n.startswith("VME_") and _face_tail(n) == _face_tail(face)]
            spec = alike[0] if len(alike) == 1 and face.startswith("VME_") else spec
        keys = spec.split("+") if spec else []
        surfaces = list(every)  # this texture's: it may add one of its own
        by_id = {s["id"]: s for s in surfaces}
        auto = spec if spec in by_id else "shell" if "shell" in by_id and set(keys) == set(by_id["shell"]["keys"]) else ""
        agree: dict[str, float] = {}
        if image and auto:
            if auto + SECOND in by_id:
                sets = uv_sets(image, keys, objs)
                second = [k.endswith(geomdump.UV1) for k in sets]
                if all(sec for sec, k in zip(second, keys) if objs[k].uvs1 is not None):
                    auto += SECOND
                elif any(second):  # some objects on one set, some on the other (112519: face, hair and hat)
                    each = {"id": auto + EACH, "label": by_id[auto]["label"] + ", each piece on the layout its print fits",
                            "keys": keys, "second": False, "sets": sets}
                    surfaces.append(each)
                    by_id[each["id"]] = each
                    auto = each["id"]
            if judge:
                for s in surfaces:
                    mesh = geomdump.joined(objs, "+".join(s.get("sets") or [k + (geomdump.UV1 if s["second"] else "") for k in s["keys"]]))
                    bases = (np.concatenate([np.full(len(objs[k].tris), regions.get(k, -1)) for k in s["keys"]])
                             if regions else None)
                    agree[s["id"]] = _agreement(image, mesh.uvs, mesh.tris, flat, bases)
                best = max(agree, key=agree.get)
                if agree[best] > 0.05 and agree[best] > 1.25 * agree.get(auto, 0):  # a clear answer only
                    auto = best
        hand = (picked or {}).get(tex)
        choice = hand if hand in by_id else auto
        if placing is not None:
            placing[tex] = {"choice": choice, "auto": auto, "hand": hand in by_id,
                            "options": [{"id": s["id"], "label": s["label"],
                                         "agree": round(agree[s["id"]], 3) if s["id"] in agree else None} for s in surfaces]}
        if choice in by_id:
            s = by_id[choice]
            for k, name in zip(s["keys"], s.get("sets") or s["keys"]):
                out.setdefault(k, (tex, (s["second"] or name.endswith(geomdump.UV1)) and objs[k].uvs1 is not None))
        else:
            for k in keys:
                out.setdefault(k, (tex, False))
    return out


def _surfaces_path() -> str:
    return os.path.join(cache_dir(), "surfaces.json")


def surface_picks() -> dict:
    """{part: {texture: surface id}}: the surfaces named by hand (set_surface)."""
    try:
        with open(_surfaces_path(), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def set_surface(o: "Opened", texture: str, choice: str = "") -> None:
    """Name by hand the surface of LEGO's mould a print lies on (a print_surfaces id), for this
    tracker part from now on; no choice: back to the one found by itself."""
    if not o.objs or texture not in {t for t, _ in o.prints.values()} | set(o.placing):
        raise ValueError(f"{texture} is no print of this part")
    known = {s["id"] for s in print_surfaces(o.objs)} | {x["id"] for x in (o.placing.get(texture) or {}).get("options", [])}
    if choice and choice not in known:
        raise ValueError(f"{choice!r} is no surface of the mould")
    with _over_lock:
        d = surface_picks()
        mine = dict(d.get(o.name, {}))
        if choice:
            mine[texture] = choice
        else:
            mine.pop(texture, None)
        d[o.name] = mine
        if not mine:
            del d[o.name]
        os.makedirs(cache_dir(), exist_ok=True)
        tmp = _surfaces_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, sort_keys=True)
        os.replace(tmp, _surfaces_path())
    _place_prints(o)


def mould_textures(mould: Mould, names: list[str]) -> list[str]:
    """The texture files of a decoration that go on this mould: the ones the element names for
    it, else (an original picked by design and decoration) every one naming its design."""
    if mould.textures:
        want = {t.lower() + ".png" for t, _r, _s in mould.textures}
        return [n for n in names if n.lower() in want]
    return list(names)


def mould_materials(orig: Original, mould: Mould, textures: list[str]) -> list[str]:
    """The LEGO colour of each region of the mould as this element has it: Shell first, then
    Exp_ColorChange_1, 2, ... (boots of another colour than the trousers). The part index keeps
    only the first, so the rest come from a set model: one fetched before (as the rest of the
    program reads them, builder_app.texture_materials), else the model of a set the element is
    in, read once and its answer kept (review/materials.json)."""
    names = {t.removesuffix(".png") for t in textures}
    known = builder_app.texture_materials()
    for n in names:
        if known.get(n):
            return known[n]
    ie = builder_app.indexed_elements().get(orig.element) if orig.element else None
    if ie is None or not names:
        return [mould.material] if mould.material else []
    path, key = _cache("materials.json"), f"{orig.element}:{mould.design}"
    with _over_lock:
        try:
            with open(path, encoding="utf-8") as f:
                kept = json.load(f)
        except (OSError, ValueError):
            kept = {}
    if key not in kept:
        found = []
        try:
            for sku in sorted(ie.sets)[:2]:
                for bi in (builder_app.instructions(sku) or {}).get("BuildingInstructions", []):
                    found = found or lego.part_materials(builder_app.model_text(sku, bi), names)
                if found:
                    break
        except Exception as e:  # noqa: BLE001 - offline: one colour for now, asked again next time
            print(f"set model for element {orig.element}: {e}")
            return [mould.material] if mould.material else []
        kept[key] = found
        with _over_lock:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(kept, f, separators=(",", ":"), sort_keys=True)
    return kept[key] or ([mould.material] if mould.material else [])


def region_colours(orig: Original, mould: Mould, textures: list[str]) -> dict[str, int]:
    """{OBJ object: LDraw colour} of the mould's regions (Shell, Exp_ColorChange_1, ...) for
    this element, through LDConfig's LEGOID comments; a region of an unknown colour is left out."""
    from .colors import lego_colors
    try:
        ldraw = lego_colors()
    except (OSError, ValueError):
        return {}
    mats = mould_materials(orig, mould, textures)
    return {("Exp_ColorChange_%d" % i if i else "Shell"): ldraw[m] for i, m in enumerate(mats) if m in ldraw}


# -- a part opened for review -------------------------------------------------------------------
@dataclass
class Opened:
    name: str
    part: TrackerPart
    text: str
    dirs: tuple[str, ...]
    flat: Flat
    fresh: dict                      # {"ok", "changed": [files], "reason"}: whether the tracker's own file is shown
    original: Original
    mould: Mould | None = None
    objs: dict | None = None         # the mould's objects, in the tracker part's frame
    prints: dict = field(default_factory=dict)  # print_objects
    residual: float = 0.0
    turned: float = 0.0              # degrees LEGO's part was turned about its upright axis to match the print (_turn_to_print, set_turn)
    turned_by_hand: bool = False     # set_turn, not _turn_to_print
    unturned: dict | None = None     # objs as fitted by shape, before any turn
    target: np.ndarray | None = None  # the tracker part's triangles they were fitted to
    error: str = ""                  # why LEGO's part could not be shown, though one was found
    kept: dict = field(default_factory=dict)  # print_diff's slow half, by texture
    placing: dict = field(default_factory=dict)  # print_objects' account of each texture's surface
    textures: list = field(default_factory=list)  # the mould's print textures
    regions: dict = field(default_factory=dict)  # region_colours: the LDraw colour of each of the mould's objects


_opened: OrderedDict = OrderedDict()
_opened_lock = threading.Lock()


def opened(name: str) -> Opened:
    with _opened_lock:
        o = _opened.get(name.lower())
    if o is None:
        raise LookupError(f"{name} is not open for review (open it again)")
    return o


def open_part(name: str, fresh: bool = True, again: bool = False) -> Opened:
    """Read the tracker part (fresh: as the tracker has it now; again: not the copy read in the
    last minutes either), find LEGO's own, fetch and fit it."""
    name = name.lower().removesuffix(".dat")
    parts = tracker_parts()
    with progress.share(0.0, 0.15, f"Reading {name}.dat"):
        local = None
        try:
            local = local_text(name)
        except FileNotFoundError:
            pass
        state, text, dirs = {"ok": False, "changed": [], "reason": ""}, local, ()
        if fresh:
            try:
                text, root = fresh_files(name, again=again)
                dirs = (root,)
                state = {"ok": True, "changed": changed_files(root), "reason": "",
                         "read": os.path.getmtime(os.path.join(root, "parts", name + ".dat"))}
            except Exception as e:  # noqa: BLE001 - offline, or gone from the tracker: the downloaded one
                state["reason"] = str(e) or type(e).__name__
        if text is None:
            raise FileNotFoundError(state["reason"] or f"{name}.dat is not in the unofficial parts")
    tp = read_header(text, parts[name].name if name in parts else name)
    flat = flatten_text(text, extra_dirs=dirs)
    with progress.share(0.15, 0.2, "Looking for LEGO's own part"):
        orig = find_original(tp, ask=True)
    o = Opened(name, tp, text, dirs, flat, state, orig)
    if tp.assembly:
        orig.moulds, orig.reason = [], "A shortcut of several parts: Review does single parts for now"
    if orig.found and len(flat.tris):
        try:
            with progress.share(0.2, 1.0):
                _fit_original(o)
        except progress.Cancelled:
            raise
        except Exception as e:  # noqa: BLE001 - the tracker part still shows
            o.objs, o.error = None, f"{type(e).__name__}: {e}"
    with _opened_lock:
        _opened[name] = o
        _opened.move_to_end(name)
        while len(_opened) > 4:
            _opened.popitem(last=False)
    return o


def _body(text: str) -> str:
    """A part's geometry lines, as written: what tells one version of the file from another."""
    return "\n".join(" ".join(l.split()) for l in text.splitlines() if l.strip()[:1] in tuple("12345"))


def _fit_original(o: Opened) -> None:
    orig = o.original
    with progress.share(0.0, 0.3, "Fetching LEGO's print"):
        names = decoration_textures(orig.decoration, orig.decoration_rev) if orig.decoration else []
    nostuds = flatten_text(o.text, extra_dirs=o.dirs, skip=STUD_RE.match).tris
    target = nostuds if len(nostuds) else o.flat.tris
    best = None
    n = len(orig.moulds)
    for i, mould in enumerate(orig.moulds):
        with progress.share(0.3 + 0.7 * i / n, 0.3 + 0.7 * (i + 1) / n, f"Fetching and fitting LEGO's mould {mould.design}"):
            try:
                objs = geomdump.load_obj(mould_obj(mould.design, mould.revision))
            except Exception as e:  # noqa: BLE001 - one mould of several may be gone
                if n == 1:
                    raise
                print(f"mould {mould.design}: {e}")
                continue
            R, t, res = fit(objs, target)
            if best is None or res < best[0]:
                best = (res, mould, {k: m.moved(m.tris @ R.T + t) for k, m in objs.items()})
    if best is None:
        raise LookupError("none of the element's moulds could be fetched")
    o.residual, o.mould, o.objs = best
    o.unturned, o.target = o.objs, target
    o.textures = mould_textures(o.mould, names)
    o.regions = region_colours(orig, o.mould, o.textures)
    _place_prints(o)
    with progress.share(0.95, 1.0, "Turning LEGO's part to its print"):
        _turn(o)


TURN_STEP = 15.0     # degrees between the turns about the upright axis _turn_to_print tries, then finer round the best
TURN_GAIN = 0.15     # how much better the prints must agree for a turn to be taken,
TURN_LEAST = 0.05    # or this much, when it also halves what they disagree on: a print over nearly the whole part agrees well at any turn (#86)


def _print_agreement(o: Opened, objs: dict) -> float:
    """How well LEGO's print, on these objects, falls where the tracker part is printed (_agreement,
    over every texture of the print)."""
    by_tex: dict[str, list[str]] = {}
    for k, (tex, _second) in o.prints.items():
        by_tex.setdefault(tex, []).append(k)
    out = []
    for tex, keys in by_tex.items():
        path = texture_path(tex)
        if path and all(k in objs for k in keys):
            uvs = np.concatenate([objs[k].uvs1 if o.prints[k][1] and objs[k].uvs1 is not None else objs[k].uvs for k in keys])
            bases = np.concatenate([np.full(len(objs[k].tris), o.regions.get(k, -1)) for k in keys]) if o.regions else None
            out.append(_agreement(path, uvs, np.concatenate([objs[k].tris for k in keys]), o.flat, bases))
    return float(np.mean(out)) if out else 0.0


def _shell(objs: dict) -> np.ndarray:
    """The points of a mould's own surfaces, without studs and print surfaces where it has others."""
    plain = [m.tris.reshape(-1, 3) for k, m in objs.items() if not k.startswith("VME_") and k != "Studs"]
    return np.concatenate(plain or [m.tris.reshape(-1, 3) for m in objs.values()])


def _turner(c: np.ndarray, deg: float):
    """Points turned about the upright axis through c."""
    a = np.radians(deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return lambda p: (p - c) @ R.T + c


def _turned_objs(objs: dict, turn) -> dict:
    return {k: m.moved(turn(m.tris.reshape(-1, 3)).reshape(m.tris.shape)) for k, m in objs.items()}


def _turns_path() -> str:
    return os.path.join(cache_dir(), "turns.json")


def turns() -> dict:
    """{part: degrees}: LEGO's parts turned by hand (set_turn), from how the shape was fitted."""
    try:
        with open(_turns_path(), encoding="utf-8") as f:
            d = json.load(f)
        return {k: float(v) for k, v in d.items()} if isinstance(d, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _keep_turn(name: str, deg: float | None) -> None:
    with _over_lock:
        d = turns()
        if deg is None and name not in d:
            return
        if deg is None:
            del d[name]
        else:
            d[name] = deg
        os.makedirs(cache_dir(), exist_ok=True)
        tmp = _turns_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, sort_keys=True)
        os.replace(tmp, _turns_path())


def _turn(o: Opened) -> None:
    """LEGO's part, as fitted by shape, turned as it was by hand, else to where its print agrees."""
    o.objs, o.turned = o.unturned, 0.0
    hand = turns().get(o.name)
    o.turned_by_hand = hand is not None
    _place_prints(o)
    if hand is None:
        moved = _turn_to_print(o, o.target)
    elif moved := bool(hand % 360):
        shell = _shell(o.unturned)
        o.objs = _turned_objs(o.unturned, _turner((shell.min(0) + shell.max(0)) / 2, hand))
        o.turned = hand % 360
    if moved:
        _place_prints(o)
    shell = _shell(o.objs)
    o.residual = float(geomdump._residual(shell[:: max(1, len(shell) // 600)],
                                          geomdump.FaceMesh(o.target, np.zeros((len(o.target), 3, 2))), np.zeros(3)))


def set_turn(o: Opened, by: float | None) -> None:
    """Turn LEGO's part by hand, by degrees more about its upright axis (#86); None: back to the
    turn found by itself. Kept for this tracker part from now on."""
    if not o.objs or o.unturned is None:
        raise ValueError("LEGO's part is not shown for this part")
    if by is not None and not np.isfinite(by):
        raise ValueError("Turn by a number of degrees")
    _keep_turn(o.name, None if by is None else (o.turned + by) % 360)
    _turn(o)


def _turn_to_print(o: Opened, target: np.ndarray) -> bool:
    """A part round its upright axis (a dish, a round tile) fits the tracker part's shape as well
    at any turn, or at each quarter turn, so the fit's turn is as good as chance for its print
    (releases #64: a mushroom dish half a turn off). Turns that fit the shape as well as the fit
    found are tried, and the one where LEGO's print agrees best with the tracker's is taken.
    True when LEGO's part was turned."""
    if not o.prints or not o.objs:
        return False
    shell = _shell(o.objs)
    sample = shell[:: max(1, len(shell) // 600)]
    mesh = geomdump.FaceMesh(target, np.zeros((len(target), 3, 2)))
    c = (shell.min(0) + shell.max(0)) / 2
    turned = lambda deg: _turner(c, deg)  # noqa: E731
    base = geomdump._residual(sample, mesh, np.zeros(3))
    fits = lambda deg: geomdump._residual(turned(deg)(sample), mesh, np.zeros(3)) <= base + 0.1  # noqa: E731
    score = lambda deg: _print_agreement(o, _turned_objs(o.objs, turned(deg)))  # noqa: E731
    now = score(0.0)
    tried = {d: score(d) for d in np.arange(TURN_STEP, 360.0, TURN_STEP) if fits(d)}
    if not tried:
        return False
    best = max(tried, key=tried.get)
    for d in (best - TURN_STEP / 3, best + TURN_STEP / 3):  # finer round the best
        if fits(d):
            tried[d] = score(d)
    best = max(tried, key=tried.get)
    gain = tried[best] - now
    if gain < TURN_GAIN and (gain < TURN_LEAST or 1 - tried[best] > 0.5 * (1 - now)):
        return False
    o.objs = _turned_objs(o.objs, turned(best))
    o.turned = float(best % 360)
    return True


def _place_prints(o: Opened) -> None:
    placing: dict = {}
    o.prints = print_objects(o.mould.design, o.textures, o.objs, o.flat, o.regions,
                             surface_picks().get(o.name), placing)
    o.placing, o.kept = placing, {}


def original_objects(o: Opened) -> list[dict]:
    """LEGO's part for the 3D view: each object's triangles and UVs, with its print's texture."""
    out = []
    for k, m in (o.objs or {}).items():
        tex, second = o.prints.get(k, (None, False))
        if k.startswith("VME_") and not tex:
            continue  # other prints' surfaces: the shell covers them
        uvs = m.uvs1 if second and m.uvs1 is not None else m.uvs
        out.append({"name": k, "color": o.regions.get(k), "tris": np.round(m.tris, 3).ravel().tolist(),
                    "uvs": np.round(uvs, 5).ravel().tolist(), "texture": tex,
                    "url": "/api/review/tex?f=" + urllib.parse.quote(tex) if tex else None})
    return out


# -- the colours of each side -------------------------------------------------------------------
def _areas(tris: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2


def part_colours(flat: Flat) -> list[dict]:
    """The colours the part's faces are given besides the part's own (16): [{code, area LDU²,
    share of the coloured area}], the most first."""
    area = _areas(flat.tris) if len(flat.tris) else np.zeros(0)
    keep = flat.tri_colors != 16
    total = float(area[keep].sum())
    out = [{"code": int(c), "area": round(float(area[flat.tri_colors == c].sum()), 2)}
           for c in np.unique(flat.tri_colors[keep])]
    for r in out:
        r["share"] = round(r["area"] / total, 4) if total else 0.0
    return sorted(out, key=lambda r: -r["area"])


def _nearest(lab: np.ndarray, codes: list[int], colors: dict, extra: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(the index into codes, the Lab distance) of the colour nearest each Lab row: by LDConfig's
    colour or by the colour LEGO's textures give that ink (colors.lego_inks), whichever is nearer.
    extra: {code: rgb} for codes LDConfig has no colour of its own for (16)."""
    from .colors import lego_inks, srgb_to_lab
    inks = lego_inks()
    refs, owner = [], []
    for i, c in enumerate(codes):
        for rgb in ((extra or {}).get(c), colors[c].rgb if c in colors and c != 16 else None, inks.get(c)):
            if rgb is not None:
                refs.append(rgb)
                owner.append(i)
    if not refs:
        return np.full(len(lab), -1), np.full(len(lab), np.inf)
    ref = srgb_to_lab(np.array(refs, np.float64))
    best, dist = np.zeros(len(lab), int), np.full(len(lab), np.inf)
    for s in range(0, len(lab), 1 << 15):
        d = np.sqrt(((lab[s:s + (1 << 15), None, :] - ref[None]) ** 2).sum(-1))
        j = d.argmin(1)
        best[s:s + (1 << 15)], dist[s:s + (1 << 15)] = np.array(owner)[j], d[np.arange(len(j)), j]
    return best, dist


def texture_colours(paths: list[str], colors: dict, least: float = 0.004) -> list[dict]:
    """The LDraw colours of a print: [{code, share of the printed pixels, rgb as the texture has
    it}], the most first. Read as Prints reads a picture (palette.quantize: the colours the print
    is made of, each then given its LDraw colour), so the blends along every edge and the shading
    of a photo-like print are not colours of their own. Under `least` of the print is left out."""
    from .colors import candidate_colors, lego_inks
    from .palette import load_image, quantize
    cand, inks = candidate_colors(colors), lego_inks()
    got: dict[int, list] = {}  # code: [source pixels, their summed rgb]
    for p in paths:
        q = quantize(*load_image(p), cand, inks=inks)
        for code, rgb, n in zip(q.cluster_codes.tolist(), q.cluster_rgb, q.cluster_pixels.tolist()):
            n /= q.scale ** 2  # in the texture's own pixels, so a small texture counts as small
            g = got.setdefault(int(code), [0.0, np.zeros(3)])
            g[0] += n
            g[1] += n * np.asarray(rgb, np.float64)
    total = sum(g[0] for g in got.values())
    out = [{"code": c, "share": round(n / total, 4), "rgb": [int(round(v)) for v in rgb / n]}
           for c, (n, rgb) in got.items() if n and n / total >= least]
    return sorted(out, key=lambda r: -r["share"])


def named_colours(name: str, colors: dict) -> list[dict]:
    """The colours Rebrickable's name of a part speaks of ("... with Black Eyes and White Pupils
    Print"): [{name, code: its LDraw colour or None}], in the order named. The longest name
    wins where one holds another (Dark Bluish Gray, not Gray)."""
    to_ld = colour_names(colors)[1]
    text, out = " " + re.sub(r"[^a-z0-9]+", " ", name.lower()) + " ", []
    for n in sorted({r["name"] for r in _colour_table().values()}, key=lambda n: -len(n)):
        key = " " + re.sub(r"[^a-z0-9]+", " ", n.lower()).strip() + " "
        if len(key) < 5 or n.startswith("["):
            continue
        at = text.find(key)
        if at >= 0:
            out.append((at, {"name": n, "code": to_ld.get(n)}))
            text = text.replace(key, " " + "#" * (len(key) - 2) + " ")
    return [r for _, r in sorted(out, key=lambda r: r[0])]


# -- check 1: the part's own faces: overlaps and gaps -------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def _box_pairs(lo: np.ndarray, hi: np.ndarray, first: np.ndarray, chunk: int = 256):
    """(i, j) of every two boxes that meet, i < j in order of their x start, at least one of them
    in `first` (a bool per box). In chunks, so a long face among thousands stays cheap."""
    order = np.argsort(lo[:, 0], kind="stable")
    lo, hi, first = lo[order], hi[order], first[order]
    end = np.searchsorted(lo[:, 0], hi[:, 0], side="right")
    n = len(lo)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        counts = end[s:e] - np.arange(s, e) - 1
        if counts.sum() <= 0:
            continue
        i = np.repeat(np.arange(s, e), counts)
        j = np.concatenate([np.arange(a + 1, end[a]) for a in range(s, e)])
        keep = (first[i] | first[j]) & np.all(lo[i, 1:] <= hi[j, 1:], 1) & np.all(lo[j, 1:] <= hi[i, 1:], 1)
        yield order[i[keep]], order[j[keep]]


def _clip(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """The part of a convex polygon inside another (2D, Sutherland-Hodgman); (0, 2) when none."""
    if (clip[1, 0] - clip[0, 0]) * (clip[2, 1] - clip[0, 1]) - (clip[1, 1] - clip[0, 1]) * (clip[2, 0] - clip[0, 0]) < 0:
        clip = clip[::-1]
    out = list(subject)
    for k in range(len(clip)):
        a, b = clip[k], clip[(k + 1) % len(clip)]
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])  # noqa: E731
        inp, out = out, []
        for n in range(len(inp)):
            p, q = inp[n], inp[(n + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp > 0 > sq) or (sp < 0 < sq):
                out.append(p + (q - p) * (sp / (sp - sq)))
        if len(out) < 3:
            return np.zeros((0, 2))
    return np.array(out)


def overlaps(tris: np.ndarray, prim: np.ndarray | None = None, winding: np.ndarray | None = None,
             tol: float = TOLERANCE, most: int = 400) -> list[dict]:
    """Places where two faces lie on each other deeper than tol: [{at, depth, area, tris}], the
    deepest first. Faces count as lying on each other when they are (nearly) in one plane, face
    the same way where their winding is known, and one reaches into the other by more than tol
    however they are slid apart (so faces that only share an edge or a corner never count).
    Two faces of primitives are not compared: those are the library's. tris: what the two
    share, as triangles to draw."""
    n = len(tris)
    if n < 2:
        return []
    prim = np.zeros(n, bool) if prim is None else prim
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ok = np.linalg.norm(nrm, axis=1) > 1e-7
    nrm = _unit(nrm)
    if winding is not None:
        nrm = nrm * np.where(winding < 0, -1.0, 1.0)[:, None]
    known = np.ones(n, bool) if winding is None else winding != 0
    lo, hi = tris.min(1) - PLANE, tris.max(1) + PLANE
    found = []
    for i, j in _box_pairs(lo, hi, ~prim & ok):
        dot = (nrm[i] * nrm[j]).sum(1)
        keep = ok[i] & ok[j] & (np.where(known[i] & known[j], dot, np.abs(dot)) > 0.99)
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        A, B, na = tris[i], tris[j], nrm[i]
        off = ((B - A[:, :1]) * na[:, None]).sum(-1)       # B's corners off A's plane
        keep = np.abs(off).max(1) <= PLANE + 0.02 * np.linalg.norm(B - B.mean(1, keepdims=True), axis=2).max(1)
        i, j, A, B, na = i[keep], j[keep], A[keep], B[keep], na[keep]
        if not len(i):
            continue
        u = _unit(A[:, 1] - A[:, 0])
        v = np.cross(na, u)
        a2 = np.stack([((A - A[:, :1]) * u[:, None]).sum(-1), ((A - A[:, :1]) * v[:, None]).sum(-1)], -1)
        b2 = np.stack([((B - A[:, :1]) * u[:, None]).sum(-1), ((B - A[:, :1]) * v[:, None]).sum(-1)], -1)
        depth = np.full(len(i), np.inf)
        for poly in (a2, b2):                               # the six edges' normals: how far apart to slide them
            for k in range(3):
                e = poly[:, (k + 1) % 3] - poly[:, k]
                ax = _unit(np.stack([-e[:, 1], e[:, 0]], -1))
                pa, pb = (a2 * ax[:, None]).sum(-1), (b2 * ax[:, None]).sum(-1)
                depth = np.minimum(depth, np.minimum(pa.max(1), pb.max(1)) - np.maximum(pa.min(1), pb.min(1)))
        for k in np.flatnonzero(depth > tol):
            found.append((float(depth[k]), int(i[k]), int(j[k]), A[k], a2[k], b2[k], u[k], v[k]))
    found.sort(key=lambda f: -f[0])
    # the same place found through several pairs of faces is one place
    group = {}
    up: dict[int, int] = {}

    def find(x):
        while up.setdefault(x, x) != x:
            up[x] = up[up[x]]
            x = up[x]
        return x
    corner: dict[tuple, int] = {}  # ... and so are overlaps of faces that touch
    for _d, i, j, *_ in found:
        up[find(i)] = find(j)
        for t in (i, j):
            for p in map(tuple, np.round(tris[t] / 1e-3).astype(np.int64)):
                up[find(t)] = find(corner.setdefault(p, t))
    for depth, i, j, A, a2, b2, u, v in found[:4 * most]:
        poly = _clip(a2, b2)
        if len(poly) < 3:
            continue
        p3 = A[0] + poly[:, :1] * u + poly[:, 1:2] * v
        area = 0.5 * abs(float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])))
        g = group.setdefault(find(i), {"depth": 0.0, "area": 0.0, "tris": [], "pts": [], "faces": set()})
        g["faces"].update((int(i), int(j)))
        g["depth"] = max(g["depth"], depth)
        g["area"] += area
        g["pts"].append(p3.mean(0))
        for k in range(1, len(p3) - 1):
            g["tris"] += [*p3[0], *p3[k], *p3[k + 1]]
    out = [{"at": np.round(np.mean(g["pts"], 0), 3).tolist(), "depth": round(g["depth"], 3),
            "area": round(g["area"], 3), "tris": np.round(g["tris"], 3).tolist(), "faces": sorted(g["faces"])}
           for g in group.values()]
    return sorted(out, key=lambda r: -r["depth"])[:most]


def gaps(tris: np.ndarray, prim: np.ndarray | None = None, lines: np.ndarray | None = None,
         tol: float = TOLERANCE, widest: float = MAX_GAP, most: int = 400) -> list[dict]:
    """Slits between faces that should meet: [{at, width, lines}], the widest first.

    An open edge (one with a face on one side only) of a face that is not a primitive's, with
    another open edge running along it more than tol and at most `widest` away, and nothing
    covering the strip between the two. Open edges that touch (a corner on another face's
    edge) or lie under the tolerance are left alone, and so is an edge an edge line (type 2)
    runs along: that is the rim of something meant to be open. lines: (n, 2, 3)."""
    n = len(tris)
    if not n:
        return []
    prim = np.zeros(n, bool) if prim is None else prim
    pts = tris.reshape(-1, 3)
    _, ids = np.unique(np.round(pts / 1e-3).astype(np.int64), axis=0, return_inverse=True)
    ids = ids.reshape(n, 3)
    a, b = ids[:, [0, 1, 2]].ravel(), ids[:, [1, 2, 0]].ravel()
    tri = np.repeat(np.arange(n), 3)
    corner = np.tile(np.arange(3), n)
    key = np.minimum(a, b) * (int(ids.max()) + 1) + np.maximum(a, b)
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    opened_ = first[(count == 1)]
    opened_ = opened_[a[opened_] != b[opened_]]
    if len(opened_) < 2:
        return []
    P0, P1 = tris[tri[opened_], corner[opened_]], tris[tri[opened_], (corner[opened_] + 1) % 3]
    D = P1 - P0
    L = np.linalg.norm(D, axis=1)
    live = L > 1e-6
    cand = live & ~prim[tri[opened_]]
    if lines is not None and len(lines):  # an edge line along it: a rim, not a slit
        seg = _unit(lines[:, 1] - lines[:, 0])
        for k in np.flatnonzero(cand):
            rel = P0[k] - lines[:, 0], P1[k] - lines[:, 0]
            along = [(r * seg).sum(1) for r in rel]
            away = [np.linalg.norm(r - al[:, None] * seg, axis=1) for r, al in zip(rel, along)]
            length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
            on = (away[0] < 2e-3) & (away[1] < 2e-3) & (np.minimum(*along) > -2e-3) & (np.maximum(*along) < length + 2e-3)
            if on.any():
                cand[k] = False
    idx = np.flatnonzero(cand)
    if not len(idx):
        return []
    from .geomdump import tri_index
    index = tri_index(tris)
    U = _unit(D)
    width = np.zeros(len(opened_))
    partner = np.full(len(opened_), -1)
    step = max(1, 400_000 // len(opened_))
    for s in range(0, len(idx), step):
        e = idx[s:s + step]
        for f in (0.25, 0.5, 0.75):
            p = P0[e] + f * D[e]                                             # (m, 3)
            rel = p[:, None] - P0[None]                                      # (m, M, 3)
            along = (rel * U[None]).sum(-1)
            d = np.linalg.norm(rel - along[..., None] * U[None], axis=-1)
            ok = live[None] & (along > 0) & (along < L[None]) & (np.abs((U[e][:, None] * U[None]).sum(-1)) > 0.85)
            ok[np.arange(len(e)), e] = False
            ok &= (d > tol) & (d <= widest)
            d = np.where(ok, d, np.inf)
            j = d.argmin(1)
            dj = d[np.arange(len(e)), j]
            hit = np.isfinite(dj)
            if not hit.any():
                continue
            # the middle of the strip between the two edges: a face there (an overlap, a wall) is no gap
            q = (p + P0[j] + along[np.arange(len(e)), j][:, None] * U[j]) / 2
            _, d2, _ = index.nearest(q[hit])
            clear = np.sqrt(d2) > np.minimum(tol, dj[hit] / 4)
            h = np.flatnonzero(hit)[clear]
            better = dj[h] > width[e[h]]
            width[e[h][better]], partner[e[h][better]] = dj[h][better], j[h][better]
    flagged = np.flatnonzero(partner >= 0)
    if not len(flagged):
        return []
    # one slit: the flagged edges that are each other's partners or share a corner
    up = {int(k): int(k) for k in flagged}

    def find(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x
    ends: dict[int, int] = {}
    for k in flagged:
        k = int(k)
        if int(partner[k]) in up:
            up[find(k)] = find(int(partner[k]))
        for vtx in (int(a[opened_[k]]), int(b[opened_[k]])):
            if vtx in ends:
                up[find(k)] = find(ends[vtx])
            ends[vtx] = k
    groups: dict[int, list[int]] = {}
    for k in flagged:
        groups.setdefault(find(int(k)), []).append(int(k))
    out = []
    for ks in groups.values():
        segs = np.array([[P0[k], P1[k]] for k in ks] + [[P0[partner[k]], P1[partner[k]]] for k in ks])
        segs = np.unique(np.round(segs, 3).reshape(len(segs), 6), axis=0)
        out.append({"at": np.round(segs.reshape(-1, 3).mean(0), 3).tolist(),
                    "width": round(float(width[ks].max()), 3), "lines": segs.ravel().tolist(),
                    "faces": sorted({int(tri[opened_[k]]) for k in ks} | {int(tri[opened_[partner[k]]]) for k in ks})})
    return sorted(out, key=lambda r: -r["width"])[:most]


def _items(text: str) -> list[tuple[int, str, tuple]]:
    """(line number, the line, its item) for every item of a file, numbered as flatten_text
    numbers them (Flat.tri_source)."""
    from .ldraw_lib import _parse_line
    return [(n, line.strip(), it) for n, line in enumerate(text.splitlines(), 1) for it in _parse_line(line)]


def face_lines(text: str, flat: Flat, faces: list[int], dirs: tuple[str, ...] = (), name: str = "",
               most: int = 16) -> list[dict]:
    """The lines of the part's files that faces come from: [{"file", "line" (from 1), "text"}],
    for quoting in a review. A face in a subfile is followed into it (s\\x.dat, line 12); one
    in a primitive is the line that places the primitive, since that is what the author wrote."""
    from .ldraw_lib import _in_p, find_file, read_text
    known: dict[str, tuple] = {}
    out, seen = [], set()
    for f in faces:
        file, items, src, M = name, _items(text), int(flat.tri_source[f]), np.eye(4)
        for _depth in range(12):
            if not 0 <= src < len(items):
                break
            kind, _c, data, sub = items[src][2]
            p = find_file(sub, None, dirs) if kind == 1 else None
            if p is None or _in_p(p):
                break
            x, y, z, a, b, c2, d, e, f2, g, h, i = data
            M = M @ np.array([[a, b, c2, x], [d, e, f2, y], [g, h, i, z], [0, 0, 0, 1.0]])
            if p not in known:
                inner = read_text(p)
                known[p] = (_items(inner), flatten_text(inner, extra_dirs=dirs))
            sub_items, local = known[p]
            if not len(local.tris):
                break
            off = np.abs(local.tris @ M[:3, :3].T + M[:3, 3] - flat.tris[f]).reshape(len(local.tris), -1).max(1)
            j = int(off.argmin())
            if off[j] > 0.01:
                break
            file, items, src = sub.replace("/", "\\"), sub_items, int(local.tri_source[j])
        if 0 <= src < len(items) and (file, items[src][0]) not in seen:
            seen.add((file, items[src][0]))
            out.append({"file": file, "line": items[src][0], "text": items[src][1]})
    out.sort(key=lambda r: (r["file"] != name, r["file"], r["line"]))
    return out[:most]


def face_check(flat: Flat, tol: float = TOLERANCE, text: str = "", dirs: tuple[str, ...] = (), name: str = "") -> dict:
    """Overlaps and gaps among the part's faces, ignoring what is under tol (LDU). With the
    part's text, each finding names the lines its faces come from ("source", face_lines)."""
    tol = float(min(max(tol, 0.001), MAX_GAP / 2))
    prim = flat.tri_prim if len(flat.tri_prim) == len(flat.tris) else None
    out = {"tolerance": tol, "faces": int(len(flat.tris)),
           "overlaps": overlaps(flat.tris, prim, flat.tri_winding, tol),
           "gaps": gaps(flat.tris, prim, flat.lines, tol)}
    for found in (out["overlaps"], out["gaps"]):
        for r in found:
            faces = r.pop("faces", [])
            if text and len(flat.tri_source) == len(flat.tris):
                r["source"] = face_lines(text, flat, faces[:40], dirs, name)
    return out


# -- check 1b: triangles that make quads ("rectifying" a file) ----------------------------------
def _number(tok: str) -> str:
    try:
        return repr(round(float(tok), 6) + 0.0)
    except ValueError:
        return tok


def rectify_file(text: str) -> dict:
    """One file's pairs of triangles that make a quad (ldraw_out.join_quads: one colour, an edge
    in common that no line runs along, in one plane, convex): {"triangles": its type 3 lines,
    "pairs": [{"lines": (a, b) from 1, "quad": the type 4 line for both}], "text": the file with
    each pair written as its quad, in the first triangle's place}. Lines keep their own spelling
    of numbers; corners are matched by value."""
    from .ldraw_out import join_quads
    src = text.splitlines()
    norm, spelt = [], {}
    for line in src:
        t = line.split()
        if t and t[0] in ("2", "3", "5") and len(t) >= 8:
            for k in range(2, len(t) - 2, 3):
                spelt.setdefault(tuple(map(_number, t[k:k + 3])), " ".join(t[k:k + 3]))
            norm.append(" ".join(t[:2] + [_number(x) for x in t[2:]]))
        else:
            norm.append(line)
    out = join_quads([norm])[0]
    corners = lambda line: [tuple(line.split()[k:k + 3]) for k in range(2, len(line.split()) - 2, 3)]  # noqa: E731
    pairs, made, new, k = [], [], [], 0
    for n, line in enumerate(norm):
        if k < len(out) and out[k] == line:
            new.append(src[n])
            k += 1
            continue
        pts = set(corners(line))
        if k < len(out) and out[k].startswith("4 ") and pts <= set(corners(out[k])):
            quad = out[k].split()[:2] + [spelt[c] for c in corners(out[k])]  # the quad, in its place
            made.append((set(corners(out[k])), len(pairs)))
            pairs.append({"lines": [n + 1, 0], "quad": " ".join(quad)})
            new.append(" ".join(quad))
            k += 1
        else:  # the second triangle of a quad made above
            for q, i in made:
                if pts <= q and not pairs[i]["lines"][1]:
                    pairs[i]["lines"][1] = n + 1
                    break
    nl = "\r\n" if "\r\n" in text else "\n"
    return {"triangles": sum(line.split()[:1] == ["3"] for line in src), "pairs": pairs,
            "text": nl.join(new) + (nl if text.endswith(("\n", "\r")) else "")}


def rectify_check(name: str, text: str, dirs: tuple[str, ...] = ()) -> dict:
    """rectify_file for the part's own file and every subfile of its own it uses (not a
    primitive, and not a file the official library has): {"files": [{"file", "triangles",
    "pairs", "text"}] with something to join, "pairs": of all of them, "checked": files read}."""
    from .ldraw_lib import _in_p, find_file, read_text
    from . import library
    official = next((s for s in library.sources() if not s.unofficial), None)
    todo, seen, files, checked = [(name, text)], {name.lower()}, [], 0
    while todo and checked < FRESH_MAX_FILES:
        file, body = todo.pop(0)
        checked += 1
        r = rectify_file(body)
        if r["pairs"]:
            files.append({"file": file, **r})
        for ref in _refs(body):
            key = ref.replace("/", "\\").lower()
            if key in seen:
                continue
            seen.add(key)
            p = find_file(ref, None, dirs)
            if p is None or _in_p(p) or (official and any(official.find(rel) for rel in _ref_rels(ref))):
                continue
            try:
                todo.append((key, read_text(p)))
            except OSError:
                pass
    return {"files": files, "pairs": sum(len(f["pairs"]) for f in files), "checked": checked}


# -- check 2: the part's colours against LEGO's print -------------------------------------------
def _raster(uv_px: np.ndarray, tris: np.ndarray, size: tuple[int, int]):
    """(pixel rows, pixel columns, the 3D point under each, its triangle) of UV triangles drawn into an image:
    uv_px (n, 3, 2) in pixels (x right, y down), tris (n, 3, 3) the corners' places."""
    w, h = size
    rows, cols, pts, which = [], [], [], []
    for n, (q, t) in enumerate(zip(uv_px, tris)):
        x0, y0 = np.floor(q.min(0)).astype(int)
        x1, y1 = np.ceil(q.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
        if x1 < x0 or y1 < y0:
            continue
        den = (q[1, 1] - q[2, 1]) * (q[0, 0] - q[2, 0]) + (q[2, 0] - q[1, 0]) * (q[0, 1] - q[2, 1])
        if abs(den) < 1e-9:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((q[1, 1] - q[2, 1]) * (xs - q[2, 0]) + (q[2, 0] - q[1, 0]) * (ys - q[2, 1])) / den
        l1 = ((q[2, 1] - q[0, 1]) * (xs - q[2, 0]) + (q[0, 0] - q[2, 0]) * (ys - q[2, 1])) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not inside.any():
            continue
        rows.append(ys[inside].astype(int))
        cols.append(xs[inside].astype(int))
        pts.append(l0[inside][:, None] * t[0] + l1[inside][:, None] * t[1] + l2[inside][:, None] * t[2])
        which.append(np.full(int(inside.sum()), n))
    if not rows:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(pts), np.concatenate(which)


def _split(tris: np.ndarray, tag: np.ndarray, longest: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Triangles cut (across their longest edge) until none has an edge over `longest`, each
    piece with its triangle's tag: many nearest-face lookups are far quicker among small faces."""
    for _ in range(14):
        e = np.linalg.norm(tris - np.roll(tris, -1, axis=1), axis=2)  # edges 0-1, 1-2, 2-0
        big = e.max(1) > longest
        if not big.any():
            break
        t, k = tris[big], e[big].argmax(1)
        i = np.arange(len(t))
        a, b, c = t[i, k], t[i, (k + 1) % 3], t[i, (k + 2) % 3]
        m = (a + b) / 2
        tris = np.concatenate([tris[~big], np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
        tag = np.concatenate([tag[~big], tag[big], tag[big]])
    return tris, tag


def surface_colours(image_size: tuple[int, int], uvs: np.ndarray, tris: np.ndarray, flat: Flat,
                    bases: np.ndarray | None = None) -> dict:
    """The tracker part's colour under every pixel of a texture: {"T": codes (h, w), -2 where
    LEGO's surface has no tracker face within SURFACE_REACH, "where": each pixel's place,
    "ppl": pixels per LDU}. None when the texture is on nothing. bases: the LDraw colour LEGO's
    own plastic has at each triangle (-1 unknown), for a mould of several colours: a tracker
    face of that colour there is unprinted, and reads 16."""
    w, h = image_size
    uv_px = np.stack([uvs[..., 0] * w, (1 - uvs[..., 1]) * h], -1)
    area3 = _areas(tris).sum()
    e1, e2 = uv_px[:, 1] - uv_px[:, 0], uv_px[:, 2] - uv_px[:, 0]
    area2 = (np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2).sum()
    if not len(flat.tris) or area3 <= 0 or area2 <= 0:
        return None
    rows, cols, pts, which = _raster(uv_px, tris, (w, h))
    if not len(rows):
        return None
    lo, hi = pts.min(0) - SURFACE_REACH, pts.max(0) + SURFACE_REACH
    close = np.all(flat.tris.max(1) >= lo, 1) & np.all(flat.tris.min(1) <= hi, 1)
    T = np.full((h, w), -2)
    if close.any():
        small, code = _split(flat.tris[close], flat.tri_colors[close])
        _, d2, j = geomdump._TriIndex(small).nearest(pts)
        near = np.sqrt(d2) <= SURFACE_REACH
        seen = code[j[near]]
        if bases is not None:
            seen = np.where(seen == np.asarray(bases)[which[near]], 16, seen)
        T[rows[near], cols[near]] = seen
    where = np.zeros((h, w, 3))
    where[rows, cols] = pts
    return {"T": T, "where": where, "ppl": float(np.sqrt(area2 / area3))}


def print_diff(image: str, uvs: np.ndarray, tris: np.ndarray, flat: Flat, colors: dict,
               tol: float = DIFF_TOLERANCE, base: int | None = None, size: int = DIFF_SIZE,
               kept: dict | None = None, bases: np.ndarray | None = None, thin: bool = True) -> dict:
    """Where a tracker part's colours differ from one texture of LEGO's print.

    The comparison is made in the texture's own space: each of its pixels is a place on LEGO's
    surface (uvs (n, 3, 2), v up; tris (n, 3, 3) in the tracker part's frame), and the tracker
    part's colour there is its nearest face's. A pixel differs only when the tracker's colour
    there is found nowhere in LEGO's print within tol (LDU), and LEGO's colour there nowhere on
    the tracker part within tol: a line drawn a little to the side, or a little thinner, is
    not a difference. thin: a line narrower than tol with none of its colour within tol on the
    other side differs too (it is missing there, or drawn somewhere else), when it is at least
    as long as tol. LEGO's pixels are read as the tracker part's own colours (the nearest,
    by LDConfig's colour or LEGO's ink for it); one unlike all of them counts as another colour.
    base: the LDraw colour of LEGO's element, when known: faces the tracker part gives that
    colour count as unprinted, like its colour 16; bases: the same per triangle of LEGO's
    surface, where the mould has regions of other colours (surface_colours). kept: a dict to
    keep the slow half in (the tracker's colour under each pixel), for another tolerance.

    {"png": a grey veil with the differing pixels left clear (RGBA PNG, the texture's layout: laid
    over either part it greys what is alike and leaves each side's own colours where they differ), "area" LDU², "share"
    of the area compared, "regions": [{at, area}], "px_per_ldu", "compared": LDU²}."""
    from PIL import Image
    from scipy import ndimage
    from .colors import srgb_to_lab
    im = Image.open(image).convert("RGBA")
    k = size / max(im.size)
    w, h = max(1, round(im.width * k)), max(1, round(im.height * k))
    px = np.asarray(im.resize((w, h), Image.NEAREST))
    kept = {} if kept is None else kept
    if "surface" not in kept:
        kept["surface"] = surface_colours((w, h), uvs, tris, flat, bases)
    if kept["surface"] is None:
        return {"png": None, "area": 0.0, "share": 0.0, "regions": [], "px_per_ldu": 0.0, "compared": 0.0}
    T, where, ppl = (kept["surface"][k] for k in ("T", "where", "ppl"))  # T: the tracker's colour at each pixel
    if base is not None:
        T = np.where(T == base, 16, T)
    valid = T != -2
    codes = [int(c) for c in np.unique(T[valid])]
    Lc = np.full((h, w), -1)                   # LEGO's colour as one of the tracker's codes, -1: another colour
    opaque = px[..., 3] >= 128
    Lc[~opaque] = 16
    inks = [c for c in codes if c != 16 or base in colors]
    if opaque.any() and inks:
        best, dist = _nearest(srgb_to_lab(px[opaque][:, :3].astype(np.float64)), inks, colors,
                              {16: colors[base].rgb} if base in colors else None)
        Lc[opaque] = np.where(dist <= 30.0, np.array(inks)[best], -1)
    r = max(tol * ppl, 0.5)
    far_L = np.ones((h, w), bool)              # the tracker's colour here is nowhere near in LEGO's print
    far_T = Lc == -1                           # LEGO's colour here is nowhere near on the tracker part
    for c in set(codes) | {16}:
        mine, theirs = Lc == c, valid & (T == c)
        if theirs.any():
            far_L[theirs] = (ndimage.distance_transform_edt(~mine)[theirs] > r) if mine.any() else True
        if mine.any():
            far_T[mine] = (ndimage.distance_transform_edt(~theirs)[mine] > r) if theirs.any() else True
    unlike = valid & (Lc != T)
    diff = unlike & far_L & far_T
    if thin:
        # A line narrower than the tolerance passes the test above wherever it is: the colour
        # beside it is always near. So a printed colour with none of itself within reach on the
        # other side also differs, where it is a line at least as long as the reach (a speck is
        # left alone, and so is the blend along an edge, a pixel or two wide).
        lone = unlike & (((Lc > -1) & (Lc != 16) & far_T) | ((T != 16) & far_L)) & ~diff
        lone = ndimage.binary_opening(lone, np.ones((2, 2), bool))
        marks, n = ndimage.label(lone, np.ones((3, 3), int))
        for i, sl in enumerate(ndimage.find_objects(marks)):
            if np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) >= max(r, 2.0) + 1:
                diff |= marks == i + 1
    if diff.any():  # what is left is the middle of each difference: shown and measured out to its own edge again
        diff = unlike & (ndimage.distance_transform_edt(~diff) <= r + 1)
    out = np.full((h, w, 4), VEIL, np.uint8)  # a veil over the print, open where it differs
    out[diff] = 0
    buf = io.BytesIO()
    Image.fromarray(out, "RGBA").save(buf, "PNG")
    labels, n = ndimage.label(diff)
    regions = []
    if n:
        sizes = ndimage.sum(diff, labels, range(1, n + 1))
        for i in np.argsort(-sizes)[:30]:
            if sizes[i] / ppl ** 2 < 0.1:  # LDU²: a few pixels
                break
            m = labels == i + 1
            regions.append({"at": np.round(where[m].mean(0), 3).tolist(), "area": round(float(sizes[i] / ppl ** 2), 2)})
    return {"png": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            "area": round(float(diff.sum() / ppl ** 2), 2), "share": round(float(diff.sum() / max(valid.sum(), 1)), 4),
            "regions": regions, "px_per_ldu": round(ppl, 2), "compared": round(float(valid.sum() / ppl ** 2), 1)}


def diff_check(o: Opened, colors: dict, tol: float = DIFF_TOLERANCE, base: int | None = None) -> dict:
    """print_diff for every texture of the opened part's print: {"textures": {file: its diff},
    "area", "share", "regions", "tolerance"}."""
    tol = float(min(max(tol, 0.1), 20.0))
    by_tex: dict[str, list[str]] = {}
    for k, (tex, _second) in o.prints.items():
        by_tex.setdefault(tex, []).append(k)
    out, area, compared, regions = {}, 0.0, 0.0, []
    for tex, keys in by_tex.items():
        path = texture_path(tex)
        if not path:
            continue
        uvs = np.concatenate([o.objs[k].uvs1 if o.prints[k][1] and o.objs[k].uvs1 is not None else o.objs[k].uvs for k in keys])
        bases = np.concatenate([np.full(len(o.objs[k].tris), o.regions.get(k, -1)) for k in keys]) if o.regions else None
        d = print_diff(path, uvs, np.concatenate([o.objs[k].tris for k in keys]), o.flat, colors, tol, base,
                       kept=o.kept.setdefault(tex, {}), bases=bases)
        out[tex] = d["png"]
        area += d["area"]
        compared += d["compared"]
        regions += d["regions"]
    return {"tolerance": tol, "textures": out, "area": round(area, 2), "compared": round(compared, 1),
            "share": round(area / compared, 4) if compared else 0.0,
            "regions": sorted(regions, key=lambda r: -r["area"])[:30]}


# -- what Rebrickable knows of the part ---------------------------------------------------------
def _colour_table() -> dict[str, dict]:
    try:
        return {r["name"]: r for r in builder_app._csv("colors")}
    except Exception:  # noqa: BLE001 - offline
        return {}


def colour_names(colors: dict) -> tuple[dict[int, str], dict[str, int]]:
    """(LDraw code -> Rebrickable's name of the colour, Rebrickable's name -> LDraw code).
    Rebrickable numbers its colours as LDraw does only up to a point (its Warm Tan is 1089,
    LDraw's 371 Medium Tan), so the two are paired by name, then by number where the shades
    agree, then by an equal shade. colors: LDConfig's, {code: LDColor}."""
    rows = list(_colour_table().values())
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())  # noqa: E731
    shade = lambda r: tuple(int(r["rgb"][i:i + 2], 16) for i in (0, 2, 4)) if len(r.get("rgb", "")) == 6 else None  # noqa: E731
    by_name, by_id, by_rgb = {norm(r["name"]): r for r in rows}, {str(r["id"]): r for r in rows}, {}
    for r in rows:
        if shade(r):
            by_rgb.setdefault((shade(r), r.get("is_trans") == "True"), r)
    to_rb, to_ld = {}, {}
    for code, c in sorted(colors.items()):
        trans = "TRANS" in norm(c.name).upper() or "ALPHA" in str(c.finish).upper()
        r = by_name.get(norm(c.name))
        if r is None:
            same = by_id.get(str(code))
            if same and shade(same) and sum(abs(a - b) for a, b in zip(shade(same), c.rgb)) <= 30:
                r = same
        if r is None:
            r = by_rgb.get((tuple(c.rgb), trans))
        if r is not None:
            to_rb[code] = r["name"]
            to_ld.setdefault(r["name"], code)
    return to_rb, to_ld


def _set_number(s) -> str:
    return str(s).split("-")[0]


# What replaced the one-word category Minifig (forums.ldraw.org/t/adding-minifig-categories/6542),
# by how the title goes on after "Minifig": the first that fits.
_MINIFIG = ((r"Torso\b.* with .*\bArms? and\b", "Upper"), (r"Hips and Legs?\b", "Lower"),
            *((rf"{w}\b", w) for w in ("Torso", "Hips", "Leg", "Arm", "Hand")), (r"Head\b(?! Wrap)", "Head"))


def category_check(tp: TrackerPart) -> str:
    """What is wrong with a part's category, "" when nothing: the bare "Minifig" is retired, whether
    a !CATEGORY line says it or the title's first word does for want of one (#81)."""
    title = tp.title.lstrip("~=_|").split(None, 1)
    if (tp.category or (title[0] if title else "")).lower() != "minifig":
        return ""
    rest = title[1] if len(title) > 1 and title[0].lower() == "minifig" else ""
    better = next((c for rx, c in _MINIFIG if re.match(rx, rest, re.I)), "")
    return ('The category is only "Minifig", which LDraw no longer uses: '
            + (f'"Minifig {better}" looks right, by its title.' if better
               else "it takes one that says which kind, like Minifig Head, Minifig Torso or Minifig Accessory."))


def header_check(tp: TrackerPart, free: dict, api: dict | None = None) -> list[dict]:
    """What the part's header says of itself, held against Rebrickable: [{"state": "ok" | "warn"
    | "info", "text"}]. free: facts(); api: facts_api(), which alone knows every set and the
    BrickLink number, so without it a set is only confirmed, never doubted."""
    out: list[dict] = []
    add = lambda state, text: out.append({"state": state, "text": text})  # noqa: E731
    if wrong := category_check(tp):
        add("warn", wrong)
    if not tp.rebrickable:
        add("info", "It names no Rebrickable number.")
    elif (api and api.get("name")) or free.get("name"):
        add("ok", f"Rebrickable {tp.rebrickable} is a part on Rebrickable.")
    else:
        add("warn", f"Rebrickable {tp.rebrickable} is not in Rebrickable's list of parts on this computer.")
    if api:
        bl = api.get("bricklink") or []
        if tp.bricklink:
            if tp.bricklink.lower() in [b.lower() for b in bl]:
                add("ok", f"BrickLink {tp.bricklink} is the number Rebrickable gives.")
            else:
                add("warn", f"BrickLink {tp.bricklink}: Rebrickable gives {', '.join(bl) if bl else 'no BrickLink number'} for this part.")
        elif bl:
            add("info", f"It names no BrickLink number; Rebrickable gives {', '.join(bl)}.")
    elif tp.bricklink:
        add("info", f"BrickLink {tp.bricklink} is not checked: that takes a Rebrickable key.")
    known = list(dict.fromkeys(_set_number(s["set"]) for s in (api["sets"] if api else [s for s in free.get("sets", []) if s.get("count")])))
    named = [_set_number(s) for s in tp.sets]
    plural = lambda xs: ("Sets " if len(xs) > 1 else "Set ") + ", ".join(xs)  # noqa: E731
    if tp.rebrickable or api:
        right, wrong = [s for s in named if s in known], [s for s in named if s not in known]
        if right:
            add("ok", f"{plural(right)}: the part is in {'them' if len(right) > 1 else 'it'}.")
        if wrong and api:
            add("warn", f"{plural(wrong)}: Rebrickable does not list the part in {'them' if len(wrong) > 1 else 'it'}.")
        elif wrong:
            add("info", f"{plural(wrong)}: not checked. Without a Rebrickable key only the sets with 3D instructions are known.")
        left = [s for s in known if s not in named]
        if left:
            more = f" and {len(left) - 8} more" if len(left) > 8 else ""
            sets = plural(left[:8]).replace("S", "s", 1)
            add("info", f"{'It names no set; the part is in' if not named else 'Not named in the header:'} {sets}{more}.")
    return out


def facts(tp: TrackerPart, orig: Original, colors: dict | None = None) -> dict:
    """Name, colours, elements and sets of the part from Rebrickable's free lists and the
    Builder app index: no key, no request besides the lists the app keeps anyway. colors:
    LDConfig's, to say which LDraw colour each of Rebrickable's is."""
    cat = builder_app.catalog()
    part = orig.part or rebrickable_part(tp)[0]
    indexed = builder_app.indexed_elements()
    table = _colour_table()
    to_ld = colour_names(colors)[1] if colors else {}
    colours, sets = [], {}
    for e in orig.elements or _part_elements(part):
        info = cat.elements.get(e) or {}
        c = table.get(info.get("color", ""), {})
        colours.append({"element": e, "name": info.get("color", ""), "hex": "#" + c["rgb"] if c.get("rgb") else "",
                        "ldraw": to_ld.get(info.get("color", ""))})
        for sku, n in (indexed[e].sets if e in indexed else {}).items():
            s = sets.setdefault(sku, {"set": sku, "count": 0, **{k: cat.sets.get(sku, {}).get(k, "") for k in ("name", "year", "theme")}})
            s["count"] += n
    for sku in tp.sets:  # the sets the part's author names
        sets.setdefault(sku, {"set": sku, "count": 0, "keyword": True,
                              **{k: cat.sets.get(sku, {}).get(k, "") for k in ("name", "year", "theme")}})
    return {"part": part, "name": builder_app.part_names().get(part, "") if part else "",
            "bricklink": tp.bricklink, "colours": colours,
            "sets": sorted(sets.values(), key=lambda s: (str(s.get("year") or ""), s["set"]), reverse=True),
            "connected": rebrickable.connected(), "source": "free"}


def facts_api(part: str) -> dict | None:
    """What Rebrickable's API adds for a part, with a key: its picture, the years it was made,
    its BrickLink numbers, and every set it is in, colour by colour. Kept a week
    (review/facts). None without a key or a part; a failed request leaves what was found."""
    if not part or not rebrickable.connected() or not re.fullmatch(r"[\w.-]{1,60}", part):
        return None
    path = _cache("facts", part + ".json")
    try:
        if time.time() - os.path.getmtime(path) < FACTS_MAX_AGE:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    except (OSError, ValueError):
        pass
    q = urllib.parse.quote(part)
    d = rebrickable._request(f"/lego/parts/{q}/")
    out = {"part": part, "name": d.get("name", ""), "image": d.get("part_img_url") or "",
           "years": [d.get("year_from"), d.get("year_to")], "url": d.get("part_url") or "",
           "bricklink": [str(x) for x in (d.get("external_ids") or {}).get("BrickLink") or []],
           "print_of": d.get("print_of") or "", "colours": [], "sets": [], "source": "api"}
    for c in (rebrickable._request(f"/lego/parts/{q}/colors/", {"page_size": 200}).get("results") or []):
        out["colours"].append({"id": c.get("color_id"), "name": c.get("color_name", ""), "sets": c.get("num_sets", 0),
                               "image": c.get("part_img_url") or "", "elements": [str(e) for e in c.get("elements") or []]})
    for c in out["colours"][:6]:  # a printed part comes in one colour, seldom a few
        res = rebrickable._request(f"/lego/parts/{q}/colors/{c['id']}/sets/", {"page_size": 200}).get("results") or []
        out["sets"] += [{"set": s.get("set_num", ""), "name": s.get("name", ""), "year": s.get("year"),
                         "image": s.get("set_img_url") or "", "colour": c["name"]} for s in res]
    out["sets"].sort(key=lambda s: (s.get("year") or 0, s["set"]), reverse=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


IMAGE_HOSTS = ("cdn.rebrickable.com",)


def remote_image(url: str) -> tuple[bytes, str] | None:
    """A picture Rebrickable's API named, through the review cache (only from its own CDN)."""
    u = urllib.parse.urlparse(url)
    if u.scheme != "https" or u.hostname not in IMAGE_HOSTS:
        raise ValueError("not a Rebrickable picture")
    path = _cache("img", hashlib.sha1(url.encode()).hexdigest())
    try:
        data = net.cached(path, url)
    except OSError:
        return None
    if not data:
        return None
    return data, "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"


THUMB_MISS_AGE = 86400.0  # a part the tracker shows no picture of is asked about again after a day
THUMB_MAX_AGE = 7 * 86400.0  # a resubmitted part gets a new picture


def thumbnail(tp: TrackerPart, get=None) -> bytes | None:
    """The Parts Tracker's small picture of a part (PNG), kept in review/thumb. The tracker files
    its pictures under a number of its own (media/parts/50050/<name>.png), which only the part's
    page names: the page is read once for it, then the picture's small version."""
    get = get or net.get
    name = tp.name.lower()
    path, miss = _cache("thumb", name + ".png"), _cache("thumb", name + ".none")
    if os.path.isfile(path) and time.time() - os.path.getmtime(path) < THUMB_MAX_AGE:
        with open(path, "rb") as f:
            return f.read()
    if os.path.isfile(miss) and time.time() - os.path.getmtime(miss) < THUMB_MISS_AGE:
        return None
    data = None
    try:
        page = (get(page_url(tp, "tracker")) or b"").decode("utf-8", "replace")
        m = re.search(r"/media/parts/(\d+)/" + re.escape(name) + r"\.png", page, re.I)
        if m:
            base = f"{TRACKER}/media/parts/{m.group(1)}"
            for url in (f"{base}/conversions/{urllib.parse.quote(name)}-thumb.png", f"{base}/{urllib.parse.quote(name)}.png"):
                try:
                    data = get(url)
                except urllib.error.HTTPError:
                    data = None
                if data and data[:4] == b"\x89PNG":
                    break
                data = None
    except OSError:  # offline: the old picture if there is one, and asked again next time
        if os.path.isfile(path):
            with open(path, "rb") as f:
                return f.read()
        return None
    if not data:
        open(miss, "w").close()
        return None
    with open(path, "wb") as f:
        f.write(data)
    return data


SET_PAGE = "https://rebrickable.com/sets/{set}/"
ELEMENT_PAGE = "https://www.lego.com/pick-and-build/pick-a-brick?query={element}"


def page_url(tp: TrackerPart, site: str, part: str = "", set_num: str = "") -> str:
    """The part's page on the Parts Tracker, Rebrickable or BrickLink, or (site "set") the
    Rebrickable page of a set it is in, or (site "element") LEGO's page of an element; set_num is
    the set's or the element's number."""
    if site == "element":  # LEGO's own page of it: Pick a Brick, searched for the element
        if not re.fullmatch(r"\d{4,9}", set_num or ""):
            raise ValueError(f"{set_num!r} is not an element number")
        return ELEMENT_PAGE.format(element=set_num)
    if site == "set":
        if not re.fullmatch(r"[A-Za-z0-9]{2,20}(-\d{1,2})?", set_num or ""):  # 60001, 60001-1, ALM6150-1
            raise ValueError(f"{set_num!r} is not a set number")
        return SET_PAGE.format(set=set_num if "-" in set_num else set_num + "-1")
    if site == "tracker":
        return PAGE_URL.format(name=urllib.parse.quote(tp.name))
    if site == "rebrickable":
        url = rebrickable.part_page(part or rebrickable_part(tp)[0])
        if url:
            return url
    if site == "bricklink" and re.fullmatch(r"[\w.-]{1,60}", tp.bricklink or ""):
        return BRICKLINK_PAGE.format(part=urllib.parse.quote(tp.bricklink))
    raise ValueError(f"No {site} page is known for {tp.name}")
