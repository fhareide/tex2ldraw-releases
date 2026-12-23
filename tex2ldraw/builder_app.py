"""Parts and decorations from the LEGO Builder app: fetching, writing and searching them.

    python -m tex2ldraw.builder_app sets [--q 103]           sets with 3D instructions
    python -m tex2ldraw.builder_app parts 10314 [--decorated] the set's elements
    python -m tex2ldraw.builder_app fetch 10314 [ELEMENT ...]  download + convert
    python -m tex2ldraw.builder_app brick 3626 --deco 1000023  one part by id
    python -m tex2ldraw.builder_app crawl [--limit 20] [--ship] index every set, for the part search

How the app itself is asked is not here: lego.py is the way to it, lego_bridge does it.

- Studs are not in the Shell mesh of most parts: the app draws them from the
  XML's <Custom2DField type="23"> grid (one stud per odd/odd grid node). We add
  them as an object "Studs" so the OBJ looks like the real part.
- An OBJ keeps a mould's second UV set (UV1) as "#vt1 u v" comment lines after the
  object's "vt" lines, one per vertex, so other OBJ readers ignore it;
  geomdump.load_obj reads it and autoparts picks the set each print lands on.

Output matches the GeomDump layout the rest of tex2ldraw reads: `GeomDump/OBJ/<design>.obj` in metres with objects
named like the textures, and textures as PNG, both under
`<output folder>/builder-app/` (config.builder_dir), which the UI and
geomdump.obj_path also search.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from . import config, lego, net
from .lego_model import (Brick, Element, Mesh, PartRef, SheetBundle, Sticker, StickerPlacement,  # noqa: F401
                         StickerSheet, split_rev, unpack)

LDD_TO_M = 0.01  # GeomDump OBJs are in metres
STUD_R, STUD_H, STUD_SEGS = 0.24, 0.17, 16  # LDD units: 4.8 mm across, 1.7 mm tall
REBRICKABLE = "https://cdn.rebrickable.com/media"
CATALOG_MAX_AGE = 7 * 24 * 3600


# -- folders ---------------------------------------------------------------
def root() -> str:
    return config.builder_dir()


def textures_dir() -> str:
    return os.path.join(root(), "textures")


def textures_dirs() -> list[str]:
    """textures_dir, then the ones of older download folders (config.old_download_dirs), read only."""
    return [textures_dir(), *(os.path.join(d, "textures") for d in config.old_download_dirs("builder-app"))]


def geomdump_dir() -> str:
    return os.path.join(root(), "GeomDump")


def _cache(*parts: str) -> str:
    p = os.path.join(root(), "cache", *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# -- catalogue -------------------------------------------------------------
# The set list (the sets the app has, with Rebrickable's names) ships with the released
# apps as data/builder_sets.json, so the picker opens without asking LEGO; a copy
# from source starts without one. refresh_sets() (the picker's "Refresh from API")
# downloads it again; a set's instructions are kept until the next refresh.
SETS_DATA = os.path.join(os.path.dirname(__file__), "data", "builder_sets.json")


def _sets_files() -> list[str]:
    """Where the set list is read from; a refresh writes all that it can."""
    return [SETS_DATA, os.path.join(root(), "cache", "builder_sets.json")]


def _load_sets_file(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d.get("skus"), list) else None
    except (OSError, ValueError, AttributeError):
        return None


@lru_cache(maxsize=4)
def _set_list(stamp: tuple) -> dict:
    found = [d for d in map(_load_sets_file, _sets_files()) if d]
    return max(found, key=lambda d: d.get("fetched", 0)) if found else {}


def set_list() -> dict:
    """{"fetched": unix time, "skus": [...], "sets": {sku: {name, year, theme}}}, newest
    of the repo copy and the one in the output folder; {} before the first refresh."""
    return _set_list(tuple(os.path.getmtime(p) if os.path.isfile(p) else 0 for p in _sets_files()))


def refresh_sets() -> dict:
    """Download the set list again (one API call plus Rebrickable's set names) and save it."""
    found = lego.skulist()
    themes = {t["id"]: t["name"] for t in _csv("themes", 0)}
    names = {}
    for r in _csv("sets", 0):
        num, _, var = r["set_num"].rpartition("-")
        if var == "1":
            names[num] = {"name": r["name"], "year": r["year"], "theme": themes.get(r["theme_id"], "")}
    out = {"fetched": int(time.time()), "skus": found, "sets": {k: names[k] for k in found if k in names}}
    text = json.dumps(out, indent=0, ensure_ascii=False, sort_keys=True)
    saved = []
    for path in _sets_files():
        if path == SETS_DATA and getattr(sys, "frozen", False):  # inside the app bundle
            continue
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text + "\n")
            saved.append(path)
        except OSError:
            pass
    return {**out, "saved": saved}


def skus() -> list[str]:
    """Product numbers that have 3D instructions in the app (fetched on first use)."""
    have = set_list()
    if not have and not lego.available():
        return []
    return (have or refresh_sets())["skus"]


def instructions(sku: str) -> dict | None:
    """The set's building instructions (None when the app has none for it)."""
    if not re.fullmatch(r"\d{3,7}", sku or ""):
        raise ValueError(f"not a product number: {sku!r}")
    return lego.instructions(sku, _cache("sets", f"{sku}.json"), set_list().get("fetched", 0))


def _model_path(sku: str, bi: dict) -> str:
    return _cache("models", f"{sku}_{bi['Id']}_{bi['Revision']}.lxfml")


def model_xml(sku: str, bi: dict) -> str:
    return lego.model(bi, _model_path(sku, bi))[0]


def set_elements(sku: str) -> list[Element]:
    """Every element of all the set's instructions (main model and sub-builds)."""
    info = instructions(sku)
    if not info:
        raise LookupError(f"set {sku} has no 3D instructions in the Builder app")
    merged: dict[str, Element] = {}
    for bi in info.get("BuildingInstructions", []):
        for el in lego.elements(model_xml(sku, bi)):
            if el.key in merged:
                merged[el.key].count += el.count
            else:
                merged[el.key] = el
    return sorted(merged.values(), key=lambda e: (not e.decorated, e.design, e.element))


# -- stickers --------------------------------------------------------------


def set_stickers(sku: str) -> list[StickerSheet]:
    """Every sticker sheet in the set's instructions, merged across them."""
    info = instructions(sku)
    if not info:
        raise LookupError(f"set {sku} has no 3D instructions in the Builder app")
    merged: dict[str, StickerSheet] = {}
    for bi in info.get("BuildingInstructions", []):
        ident = (bi["Id"], bi["Revision"])
        for s in lego.stickers(model_xml(sku, bi), ident):
            m = merged.setdefault(s.sheet, StickerSheet(s.sheet, s.revision, s.element))
            if ident not in m.instructions:
                m.instructions.append(ident)
            for st in s.stickers:
                have = next((x for x in m.stickers if x.texture == st.texture), None)
                if have is None:
                    m.stickers.append(st)
                else:
                    have.placements += st.placements
    for m in merged.values():
        m.stickers.sort(key=lambda x: x.index)
    return sorted(merged.values(), key=lambda s: s.element)


# -- names and pictures ----------------------------------------------------
# The Builder API has numbers only. Names come from Rebrickable's daily CSV
# dumps (no API key), pictures from LEGO's element renders and Rebrickable's
# set thumbnails, all cached under cache/.
def _csv(name: str, max_age: float | None = CATALOG_MAX_AGE) -> list[dict]:
    data = net.cached(_cache("rebrickable", f"{name}.csv.gz"), f"{REBRICKABLE}/downloads/{name}.csv.gz", max_age)
    return list(csv.DictReader(io.StringIO(gzip.decompress(data).decode("utf-8")))) if data else []


@dataclass
class Catalog:
    sets: dict      # "75575" -> {"name", "year", "theme"}
    elements: dict  # element id -> {"part", "name", "color"}


@lru_cache(maxsize=1)
def _part_names(stamp: int) -> dict:
    try:
        return {r["part_num"]: r["name"] for r in _csv("parts")}
    except Exception:  # offline: remembered as empty, so a long list does not retry per row
        return {}


def part_names() -> dict[str, str]:
    """Rebrickable's name for every part number, for the moulds LEGO's own data only numbers.
    Empty when Rebrickable can't be reached, so callers keep whatever name they have."""
    return _part_names(int(time.time() // CATALOG_MAX_AGE))


def part_name(number: str) -> str:
    """Rebrickable's name for a part number, "" when it has none.

    Rebrickable (like LDraw) splits one mould into 3626a, 3626b and 3626c where LEGO's own
    data has only 3626, so a plain lookup misses exactly the commonest parts. The variants
    differ in the stud or groove the number does not pin down, so what their names agree on
    names the mould: "Minifig Head [Plain] [Solid Stud]" and its siblings give "Minifig Head".
    """
    names = part_names()
    if names.get(number):
        return names[number]
    found = sorted({names[number + s] for s in "abcde" if names.get(number + s)})
    if not found:
        return ""
    keep = os.path.commonprefix(found)
    if len(found) > 1:
        keep = keep[:keep.rfind(" ")]  # the last word of the prefix may be half of a longer one
    keep = re.sub(r"(?:\s*\[[^\]]*\])+$", "", keep)        # [Plain], [Hollow Stud]: not the mould
    keep = re.sub(r"\s+(?:with(?:out)?|and|in|for)$", "", keep)  # the "with" of "with Groove"
    keep = keep.rstrip(" ,-([")
    return keep if len(keep) > 2 else ""


@lru_cache(maxsize=1)
def _elements(stamp: int) -> dict:
    parts = _part_names(stamp)
    colors = {r["id"]: r["name"] for r in _csv("colors")}
    return {r["element_id"]: {"part": r["part_num"], "name": parts.get(r["part_num"], ""),
                              "color": colors.get(r["color_id"], "")} for r in _csv("elements")}


@lru_cache(maxsize=1)
def _by_lego_design(stamp: int) -> dict[str, tuple[dict, ...]]:
    out: dict[str, list[dict]] = {}
    parts, colors = _part_names(stamp), {r["id"]: r["name"] for r in _csv("colors")}
    for r in _csv("elements"):
        if r["design_id"]:
            out.setdefault(r["design_id"], []).append(
                {"element": r["element_id"], "part": r["part_num"],
                 "name": parts.get(r["part_num"], ""), "color": colors.get(r["color_id"], "")})
    return {k: tuple(v) for k, v in out.items()}


def lego_design_elements(design_id: str) -> tuple[dict, ...]:
    """The elements Rebrickable lists under a LEGO design id, () when it lists none.

    The design_id column of the elements dump is LEGO's own number for a part, which for a
    printed part is a number of the print rather than of the mould - the same number LDD
    files its decorations under. That is what ties an LDD print to a real catalogued part.
    Needs no API key: the dump is the free CDN one every other lookup here uses.
    """
    if not design_id:
        return ()
    try:
        return _by_lego_design(int(time.time() // CATALOG_MAX_AGE)).get(design_id, ())
    except Exception:  # offline: callers fall back to the number they already have
        return ()


def catalog() -> Catalog:
    """Set names (from the set list) and element names; elements empty when Rebrickable can't be reached."""
    try:
        elements = _elements(int(time.time() // CATALOG_MAX_AGE))
    except Exception:  # offline: numbers only
        elements = {}
    return Catalog(set_list().get("sets", {}), elements)


def image(kind: str, ident: str) -> tuple[bytes, str] | None:
    """(bytes, content type) of a set ("set") or element ("element") picture."""
    if not re.fullmatch(r"\d{1,9}", ident or ""):
        raise ValueError(f"bad id {ident!r}")
    if kind == "set":
        urls = [f"{REBRICKABLE}/thumbs/sets/{ident}-1.jpg/250x250p.jpg"]
        if lego.available():  # the app's own picture of the model
            urls.append(lego.picture_url(kind, ident, instructions(ident)))
    elif kind == "element":
        urls = [lego.picture_url(kind, ident) if lego.available() else None,
                f"{REBRICKABLE}/thumbs/parts/elements/{ident}.jpg/85x85p.jpg"]
    else:
        raise ValueError(kind)
    miss = _cache("img", f"{kind}_{ident}.none")
    if os.path.isfile(miss) and time.time() - os.path.getmtime(miss) < CATALOG_MAX_AGE:
        return None
    for i, url in enumerate(urls):
        if not url:
            continue
        path = _cache("img", f"{kind}_{ident}_{i}")
        try:
            data = net.cached(path, url)
        except (urllib.error.URLError, OSError):
            continue
        if data:
            return data, "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
    open(miss, "w").close()
    return None


# -- the PDF instructions --------------------------------------------------
# The app's API has none; LEGO's instructions page for the set lists each booklet (name, size and
# a link to its PDF). The page without a locale goes to the visitor's own country, whose booklets
# may differ. Read from the page's HTML, so a change there finds none: the page link still works.
BI_PAGE = "https://www.lego.com/service/building-instructions/{sku}"


def booklets(sku: str) -> dict:
    """{"page": LEGO's instructions page for the set, "items": its booklets} (kept a week)."""
    if not re.fullmatch(r"\d{3,7}", sku or ""):
        raise ValueError(f"not a product number: {sku!r}")
    page = BI_PAGE.format(sku=sku)
    path = _cache("booklets", f"{sku}.json")
    if os.path.isfile(path) and time.time() - os.path.getmtime(path) < CATALOG_MAX_AGE:
        with open(path, encoding="utf-8") as f:
            return {"page": page, "items": json.load(f)}
    items = lego.booklets(page)
    if items:  # none may be a changed page or a hiccup: asked again next time
        with open(path, "w", encoding="utf-8") as f:
            json.dump(items, f)
    return {"page": page, "items": items}


# -- bundles ---------------------------------------------------------------


def latest_revision(kind: str, ident: str) -> str:
    found = lego.revisions(kind, ident)
    if not found:
        raise LookupError(f"{kind[:-1].lower()} {ident} is not in the Builder app")
    return found[-1]


def read_mould(design: str, revision: str = "") -> Brick:
    """A mould as the app has it (newest revision when none is given)."""
    revision = revision or latest_revision("Bricks", design)
    return lego.brick(design, revision, _cache("bricks", f"{design}_{revision}.bundle"))


# -- studs -----------------------------------------------------------------
def _matrix(s: str) -> tuple[np.ndarray, np.ndarray]:
    """LDD 'a,b,...,l' -> (R, t) with p' = p @ R + t."""
    n = [float(x) for x in s.split(",")]
    return np.array(n[:9]).reshape(3, 3), np.array(n[9:12])


def _axis_angle(attrs: dict) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) from angle/ax/ay/az/tx/ty/tz, the turn written out as an axis and degrees."""
    a = np.array([float(attrs.get(k, 0)) for k in ("ax", "ay", "az")])
    t = np.array([float(attrs.get(k, 0)) for k in ("tx", "ty", "tz")])
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.eye(3), t
    a, rad = a / n, np.radians(float(attrs.get("angle", 0)))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return (np.eye(3) + np.sin(rad) * K + (1 - np.cos(rad)) * (K @ K)).T, t


def placement(attrs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Where a piece of the primitive XML sits: (R, t) with p' = p @ R + t.

    The app's bundled XML carries both forms; LDD's own db has the axis and angle only.
    """
    return _matrix(attrs["transformation"]) if attrs.get("transformation") else _axis_angle(attrs)


def stud_positions(xml: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(centre, up) of every stud in the part's type 23 connectivity fields (LDD units)."""
    out = []
    for m in re.finditer(r'<Custom2DField\s+([^>]*)>(.*?)</Custom2DField>', xml, re.S):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
        if attrs.get("type") != "23":
            continue
        R, t = placement(attrs)
        rows = [r.strip().rstrip(",").split(",") for r in m.group(2).strip().splitlines() if r.strip()]
        for j, row in enumerate(rows):
            for i, cell in enumerate(row):
                if i % 2 and j % 2 and not cell.strip().startswith("29:"):
                    out.append((np.array([i * 0.4, 0, j * 0.4]) @ R + t, np.array([0, 1.0, 0]) @ R))
    return out


def stud_mesh(xml: str, shell: np.ndarray | None = None) -> Mesh | None:
    """Closed cylinders on the studs, skipping any the shell already models (heads, hollow studs)."""
    v, f, mids = [], [], []
    a = np.linspace(0, 2 * np.pi, STUD_SEGS, endpoint=False)
    for c, up in stud_positions(xml):
        up = up / np.linalg.norm(up)
        if shell is not None and len(shell):
            d = shell - c
            h = d @ up
            r = np.linalg.norm(d - np.outer(h, up), axis=1)
            if np.any((h > 0.5 * STUD_H) & (r < STUD_R * 1.1)):
                continue
        x = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1.0])
        x /= np.linalg.norm(x)
        z = np.cross(x, up)
        ring = c + np.outer(np.cos(a), x) * STUD_R + np.outer(np.sin(a), z) * STUD_R
        o, mid = len(v), c + up * STUD_H / 2
        v += [*ring, *(ring + up * STUD_H), c + up * STUD_H]
        top = o + 2 * STUD_SEGS
        for k in range(STUD_SEGS):
            k2 = (k + 1) % STUD_SEGS
            f += [[o + k, o + STUD_SEGS + k2, o + k2], [o + k, o + STUD_SEGS + k, o + STUD_SEGS + k2],
                  [top, o + STUD_SEGS + k2, o + STUD_SEGS + k]]
            mids += [mid] * 3
    if not v:
        return None
    v, f, mids = np.array(v), np.array(f), np.array(mids)
    # counter-clockwise seen from outside, like the exported meshes
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    inward = np.einsum("ij,ij->i", n, v[f].mean(1) - mids) < 0
    f[inward] = f[inward][:, ::-1]
    return Mesh("Studs", v, np.zeros((len(v), 2)), f)


# -- writing ---------------------------------------------------------------
def meshes_obj(meshes: list[Mesh], comment: str) -> str:
    """The meshes as one OBJ in metres, each an object of its own (the GeomDump layout)."""
    out = [f"# {comment}"]
    nv = 0
    for m in meshes:
        out.append(f"o {m.name}")
        out += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in m.v * LDD_TO_M]
        out += [f"vt {u:.6f} {w:.6f}" for u, w in m.vt]
        if m.vt1 is not None and len(m.vt1) == len(m.vt):
            out += [f"#vt1 {u:.6f} {w:.6f}" for u, w in m.vt1]
        out += [f"f {a + nv}/{a + nv} {b + nv}/{b + nv} {c + nv}/{c + nv}" for a, b, c in m.f + 1]
        nv += len(m.v)
    return "\n".join(out) + "\n"


def obj_text(brick: Brick, studs: bool = True) -> str:
    meshes = list(brick.meshes)
    if studs and brick.xml:
        shell = next((m.v for m in meshes if m.name == "Shell"), None)
        s = stud_mesh(brick.xml, shell)
        if s:
            meshes.append(s)
    return meshes_obj(meshes, f"{brick.design};{brick.revision} from the LEGO Builder app, metres, Y up, {OBJ_UV1}")


OBJ_UV1 = "with UV1"  # in the first line of OBJs that keep the second UV set; older ones lack it


def upgrade_obj(path: str) -> bool:
    """Write a Builder app OBJ from before UV1 was kept again, from its cached bundle (no
    download). True when it was rewritten."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            first = f.readline()
    except OSError:
        return False
    m = re.match(r"# (\w+);(\w+) from the LEGO Builder app", first)
    if not m or OBJ_UV1 in first:
        return False
    design, revision = m.groups()
    if not lego.available():
        return False
    try:
        brick = lego.brick(design, revision, _cache("bricks", f"{design}_{revision}.bundle"), download=False)
        if brick is None:
            return False
        with open(path, encoding="utf-8", errors="replace") as f:
            studs = any(line.strip() == "o Studs" for line in f)
        write_once(path, obj_text(brick, studs), True)
    except Exception as e:  # noqa: BLE001 - keep the old OBJ rather than none
        print(f"Could not update {path}: {e}", file=sys.stderr)
        return False
    return True


def write_once(path: str, data: bytes | str, overwrite: bool) -> bool:
    if os.path.exists(path) and not overwrite:
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data.encode() if isinstance(data, str) else data)
    return True


def import_brick(design: str, revision: str = "", overwrite: bool = False, studs: bool = True) -> dict:
    """Download one mould (newest revision when none is given) and write its OBJ
    (+ LDD XML, partinfo, shell texture)."""
    brick = read_mould(design, revision)
    revision = brick.revision
    dump = geomdump_dir()
    obj = os.path.join(dump, "OBJ", f"{design}.obj")
    wrote = write_once(obj, obj_text(brick, studs), overwrite)
    if brick.xml:
        write_once(os.path.join(dump, "LDD", f"{design}.xml"), brick.xml, overwrite)
    if brick.partinfo:
        write_once(os.path.join(dump, "LDD", f"{design}.partinfo.json"), json.dumps(brick.partinfo, indent=1), overwrite)
    if brick.shell_png:
        write_once(os.path.join(dump, "LDD", f"{design}.shell.png"), brick.shell_png, overwrite)
    return {"design": design, "revision": revision, "obj": obj, "written": wrote,
            "meshes": [m.name for m in brick.meshes], "studs": len(stud_positions(brick.xml)),
            "surfaces": brick.decoration_surfaces, "name": brick.partinfo.get("Name", "")}


def import_revision(design: str, revision: str) -> str:
    """Fetch one revision of a mould beside the one <design>.obj is of (revisions.py); its OBJ's path."""
    from .lego_parts import rev_name
    path = os.path.join(geomdump_dir(), "OBJ", f"{rev_name(design, revision)}.obj")
    write_once(path, obj_text(read_mould(design, revision)), False)
    return path


def mould_revisions(design: str) -> list[str]:
    """Every revision of a mould the Builder app has, oldest first."""
    return list(lego.revisions("Bricks", design))


def import_decoration(deco: str, revision: str = "", overwrite: bool = False) -> list[str]:
    """Download a decoration (newest revision when none is given) and write its textures."""
    revision = revision or latest_revision("Decorations", deco)
    names = []
    for name, png in lego.decoration(deco, revision, _cache("decorations", f"{deco}_{revision}.bundle")).items():
        fn = f"{name}.png"
        write_once(os.path.join(textures_dir(), fn), png, overwrite)
        names.append(fn)
    return sorted(names)


def stickers_dir() -> str:
    return os.path.join(root(), "stickers")


def stickers_dirs() -> list[str]:
    """stickers_dir, then the ones of older download folders, read only (like textures_dirs)."""
    return [stickers_dir(), *(os.path.join(d, "stickers") for d in config.old_download_dirs("builder-app"))]


def sheet_folder(sheet: StickerSheet) -> str:
    """builder-app/stickers/<sheet element>: the stickers' textures and sheet.json."""
    return os.path.join(stickers_dir(), sheet.element or sheet.sheet)


def _mesh_json(m: Mesh) -> dict:
    return {"v": np.round(m.v, 5).tolist(), "vt": np.round(m.vt, 5).tolist(), "f": m.f.tolist()}


def _relative(bone: str, host_bone: str) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) taking the sticker's frame into its part's: p_part = p @ R + t (LDD units)."""
    Rs, ts = _matrix(bone)
    Rh, th = _matrix(host_bone)
    return Rs @ Rh.T, (ts - th) @ Rh.T


def _bend(v: np.ndarray) -> float:
    """How far a placed sticker's points are from one plane (LDD units): 0 for a flat one."""
    if len(v) < 4:
        return 0.0
    c = v - v.mean(0)
    n = np.linalg.svd(c, full_matrices=False)[2][-1]
    return float(np.abs(c @ n).max())


FLAT_BEND = 0.005  # LDD units (0.125 LDU): placed stickers bent less than this are flat


def sheet_have(sheet: StickerSheet) -> bool:
    """The sheet's sheet.json and every sticker texture are on disk."""
    folder = sheet_folder(sheet)
    return os.path.isfile(os.path.join(folder, "sheet.json")) and all(
        os.path.isfile(os.path.join(folder, f"{s.texture}.png")) for s in sheet.stickers)


def import_sticker_sheet(sku: str, sheet: StickerSheet, overwrite: bool = False, step=None,
                         hosts: bool = True) -> dict:
    """Download a sheet's bundles (one per set of instructions using it) and write its stickers'
    textures plus sheet.json: each sticker's shape and every place it is stuck, relative to its part.
    hosts: also fetch the moulds of the parts they are stuck on, when their OBJ is missing."""
    bundles, errors = [], []
    for bi_id, bi_rev in sheet.instructions:
        ident, rev = lego.sheet_ref(sku, bi_id, bi_rev, sheet.sheet, sheet.revision,
                                    _cache("manifests", f"{sku}_{bi_id}_{bi_rev}.json"), set_list().get("fetched", 0))
        if step:
            step(f"sticker sheet {sheet.element or sheet.sheet}")
        try:
            bundles.append(lego.sticker_sheet(ident, rev, _cache("stickersheets", f"{ident}_{rev}.bundle")))
        except Exception as e:
            errors.append(f"sticker sheet {ident};{rev}: {type(e).__name__}: {e}")
    folder = sheet_folder(sheet)
    textures, shapes, placed, rotations = {}, {}, {}, {}
    for b in bundles:
        textures.update(b.textures), shapes.update(b.shapes), placed.update(b.placed), rotations.update(b.rotations)
    path = os.path.join(folder, "sheet.json")
    try:
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = {}
    old_stickers = {s["texture"]: s for s in old.get("stickers", [])}
    written, stickers = [], []
    for st in sheet.stickers:
        fn = f"{st.texture}.png"
        if st.texture in textures:
            write_once(os.path.join(folder, fn), textures[st.texture], overwrite)
        if os.path.isfile(os.path.join(folder, fn)):
            written.append(fn)
        else:
            errors.append(f"sticker {st.texture}: no texture in the sheet bundle")
        prev = old_stickers.get(fn, {})
        # placements from other sets stay; this set's are written again
        places = [p for p in prev.get("placements", []) if p.get("set") != sku]
        for p in st.placements:
            m = placed.get(p.brick)
            R, t = _relative(p.bone, p.host_bone)
            bend = _bend(m.v) if m is not None else 0.0
            places.append({"set": sku, "brick": p.brick, "host_part": p.host,
                           "host": p.host_design, "host_revision": p.host_revision,
                           "material": p.host_material, "R": np.round(R, 9).tolist(), "t": np.round(t, 6).tolist(),
                           "flat": bend < FLAT_BEND, "bend": round(bend, 4),
                           "mesh": _mesh_json(m) if m is not None else None})
        shape = shapes.get(st.shape)
        entry = {"index": st.index, "texture": fn, "texture_rev": st.texture_rev, "shape": st.shape,
                 "shape_rev": st.shape_rev, "rotation": rotations.get(st.index, prev.get("rotation", 0)),
                 "mesh": _mesh_json(shape) if shape is not None else prev.get("mesh"), "placements": places}
        if entry["mesh"] is None:
            errors.append(f"sticker {st.texture}: no shape {st.shape} in the sheet bundle")
        stickers.append(entry)
    # stickers only other sets use stay too
    stickers += [s for t, s in old_stickers.items() if t not in {f"{x.texture}.png" for x in sheet.stickers}]
    stickers.sort(key=lambda s: s["index"])
    data = {"sheet": sheet.sheet, "revision": sheet.revision, "element": sheet.element,
            "sets": sorted(set(old.get("sets", [])) | {sku}), "stickers": stickers}
    if bundles or not old:
        write_once(path, json.dumps(data, separators=(",", ":")), True)
    # the parts the stickers are stuck on: their OBJ places the stickers on the LDraw part
    bricks = []
    if hosts:
        from .geomdump import obj_path
        for design, rev in host_moulds(sheet):
            if not overwrite and obj_path(design):
                continue
            if step:
                step(f"mould {design}")
            try:
                bricks.append(import_brick(design, rev, overwrite))
            except Exception as e:
                errors.append(f"brick {design};{rev}: {type(e).__name__}: {e}")
    return {"element": sheet.element, "sheet": sheet.sheet, "design": "", "decoration": "",
            "bricks": bricks, "textures": written, "folder": folder, "errors": errors, "sticker": True}


def host_moulds(sheet: StickerSheet) -> list[tuple[str, str]]:
    """(design, revision) of every part the sheet's stickers are stuck on."""
    return list(dict.fromkeys((p.host_design, p.host_revision) for s in sheet.stickers for p in s.placements))


def sheet_steps(sheet: StickerSheet, overwrite: bool = False) -> int:
    """Downloads import_sticker_sheet makes: one bundle per set of instructions, plus missing host moulds."""
    from .geomdump import obj_path
    return len(sheet.instructions) + sum(1 for d, _ in host_moulds(sheet) if overwrite or not obj_path(d))


def element_steps(el: Element) -> int:
    """Downloads import_element makes: one per distinct mould, one for the decoration."""
    return len({(p.design, p.revision) for p in el.parts}) + bool(el.decoration)


def import_element(el: Element, overwrite: bool = False, studs: bool = True, step=None) -> dict:
    """One element: every mould it is made of, plus its decoration's textures.
    step(text) is called before each download (for a progress bar)."""
    bricks, errors, seen = [], [], set()
    for p in el.parts:
        if (p.design, p.revision) in seen:  # e.g. both hands of a minifig
            continue
        seen.add((p.design, p.revision))
        if step:
            step(f"mould {p.design}")
        try:
            bricks.append(import_brick(p.design, p.revision, overwrite, studs))
        except Exception as e:
            errors.append(f"brick {p.design};{p.revision}: {type(e).__name__}: {e}")
    textures = []
    if el.decoration:
        if step:
            step(f"decoration {el.decoration}")
        try:
            textures = import_decoration(el.decoration, el.decoration_rev, overwrite)
        except Exception as e:
            errors.append(f"decoration {el.decoration};{el.decoration_rev}: {type(e).__name__}: {e}")
    return {"element": el.element, "design": el.design, "decoration": el.decoration,
            "bricks": bricks, "textures": textures, "errors": errors,
            "mapping": [{"part": p.design, "texture": t, "surface": s} for p in el.parts for t, _, s in p.decoration]}


def texture_materials() -> dict[str, list[str]]:
    """Texture name (no .png) -> the LEGO colour ids of the part it is printed on, one per
    mesh in the order Shell, Exp_ColorChange_1, _2, ...: a multi-colour mould says each
    region's colour this way, materials="1:0,5:0,192:0,106:0" (112233, a fish head: white
    eyes, tan helmet, reddish brown trim, orange face). From the set models fetched so far."""
    folder = os.path.join(root(), "cache", "models")
    if not lego.available():
        return {}
    try:
        names = sorted(f for f in os.listdir(folder) if f.endswith(".lxfml"))
    except OSError:
        return {}
    return _texture_materials(folder, tuple((f, os.path.getmtime(os.path.join(folder, f))) for f in names))


@lru_cache(maxsize=4)
def _texture_materials(folder: str, stamp: tuple) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, _ in stamp:
        try:
            found = lego.texture_materials(os.path.join(folder, name))
        except OSError:
            continue
        for tex, mats in found.items():
            out.setdefault(tex, mats)
    return out


def texture_designs() -> dict[str, list[str]]:
    """Texture design ID -> the moulds it is printed on, from the set models fetched so far.

    Newer prints are named after their own design (VME_11220608_2DP_Top_1 on
    mould 8165), which data/design_items.json may not know yet; the models say
    it on each part: designID="8165;A" ... decoration="1083881_0_VME_11220608_...".
    """
    folder = os.path.join(root(), "cache", "models")
    if not lego.available():
        return {}
    try:
        names = sorted(f for f in os.listdir(folder) if f.endswith(".lxfml"))
    except OSError:
        return {}
    return _texture_designs(folder, tuple((f, os.path.getmtime(os.path.join(folder, f))) for f in names))


@lru_cache(maxsize=4)
def _texture_designs(folder: str, stamp: tuple) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, _ in stamp:
        try:
            found = lego.texture_designs(os.path.join(folder, name))
        except OSError:
            continue
        for tex, design in found:
            moulds = out.setdefault(tex, [])
            if design not in moulds:
                moulds.append(design)
    return out


def element_dict(el: Element, cat: Catalog | None = None) -> dict:
    d = asdict(el)
    d["key"], d["decorated"] = el.key, el.decorated
    d.update((cat or catalog()).elements.get(el.element, {}))
    return d


def sheet_dict(sheet: StickerSheet, cat: Catalog | None = None) -> dict:
    """A sticker sheet as the picker lists it, next to the elements."""
    d = {"key": sheet.key, "sticker": True, "element": sheet.element, "sheet": sheet.sheet,
         "revision": sheet.revision, "count": len(sheet.stickers), "placements": sheet.placements,
         "stickers": [{"index": s.index, "texture": s.texture, "shape": s.shape, "count": len(s.placements),
                       "hosts": sorted({p.host_design for p in s.placements})} for s in sheet.stickers]}
    d.update((cat or catalog()).elements.get(sheet.element, {}))
    d["name"] = d.get("name") or f"Sticker sheet {sheet.element or sheet.sheet}"
    return d


# -- part index ------------------------------------------------------------
# The API can't be asked which sets have a part, so every set's models are read
# once (crawl) and their elements kept per set, as cache/index/<sku>.json. The
# whole index ships with the released apps as data/builder_parts.json.gz (crawl
# --ship; not part of this repo), and the files in cache/index (sets crawled here, e.g. new ones after
# a refresh of the set list) are laid over it. The models themselves are not
# kept: all of them are some GB, the elements a few MB.
PARTS_DATA = os.path.join(os.path.dirname(__file__), "data", "builder_parts.json.gz")
CRAWL_DELAY = (0.2, 0.6)  # seconds between requests, picked at random


def index_dir() -> str:
    return os.path.join(root(), "cache", "index")


def model_text(sku: str, bi: dict) -> str:
    """As model_xml, but a model that has to be downloaded is not kept."""
    return lego.model(bi, _model_path(sku, bi), keep=False)[0]


def indexed_skus() -> set[str]:
    """Sets the index has, shipped or crawled here."""
    return set(index())


def crawl(skus_: list[str] | None = None, delay: tuple[float, float] = CRAWL_DELAY, limit: int = 0,
          step=None, cancelled=lambda: False) -> int:
    """Index every set the index lacks (or the ones given), politely: a random pause of
    delay seconds after each download. step(i, n, sku) is called before each set.
    Returns how many sets were indexed."""
    have = indexed_skus()
    todo = [s for s in (skus_ or skus()) if skus_ or s not in have]
    if limit:
        todo = todo[:limit]

    def indexed():
        _stamp_seen[1] = None  # the next look-up sees it
    cache = os.path.join(root(), "cache")
    return lego.crawl(todo, index_dir(), os.path.join(cache, "sets"), os.path.join(cache, "models"),
                      set_list().get("fetched", 0), delay, step, cancelled, indexed)


def ship_index(path: str = PARTS_DATA) -> int:
    """Write the whole index (shipped and crawled here) to one file; how many sets it has."""
    idx = index()
    data = json.dumps({"fetched": int(time.time()), "sets": idx}, separators=(",", ":"), sort_keys=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(data)
    return len(idx)


_stamp_seen: list = [0.0, None]  # when the index was last looked at, and what it was then
INDEX_RECHECK = 60  # seconds: a crawl adds a set every second or two, the lists need not follow each one


def _index_stamp() -> tuple:
    """What the index is now, looked at no more than once a minute: rebuilding the lookups from
    a couple of thousand sets takes seconds, so a crawl adding to it must not cost that per click."""
    d = index_dir()
    now = time.time()
    if _stamp_seen[1] is not None and _stamp_seen[1][2] == d and now - _stamp_seen[0] < INDEX_RECHECK:
        return _stamp_seen[1]
    stamp = (os.path.getmtime(PARTS_DATA) if os.path.isfile(PARTS_DATA) else 0,
             os.path.getmtime(d) if os.path.isdir(d) else 0, d)
    _stamp_seen[:] = [now, stamp]
    return stamp


# One build of the index's look-ups at a time: the start-up warm-up and the first list asking
# for them would otherwise each build them, and slow each other down.
_build_lock = threading.RLock()


def _index(stamp: tuple) -> dict:
    with _build_lock:
        return _index_built(stamp)


@lru_cache(maxsize=2)
def _index_built(stamp: tuple) -> dict:
    out: dict = {}
    shipped = 0.0
    try:
        with gzip.open(PARTS_DATA, "rt", encoding="utf-8") as f:
            data = json.load(f)
        out.update(data.get("sets", {}))
        shipped = data.get("fetched", 0)
    except (OSError, ValueError):
        pass
    d = stamp[2]
    for entry in os.scandir(d) if os.path.isdir(d) else ():
        # a set crawled here before the shipped index was written is in it already
        if entry.name.endswith(".json") and (entry.name[:-5] not in out or entry.stat().st_mtime > shipped):
            try:
                with open(entry.path, encoding="utf-8") as f:
                    out[entry.name[:-5]] = json.load(f)
            except (OSError, ValueError):
                pass
    return out


def index() -> dict[str, dict]:
    """sku -> {"bi": ..., "elements": [packed element, ...]} for every indexed set."""
    return _index(_index_stamp())


@dataclass
class IndexedElement:
    el: Element
    sets: dict[str, int]  # sku -> how many in it

    @property
    def moulds(self) -> list[str]:
        """The design it is listed under: its first part, not the assembly. A printed element
        of several parts is always an assembly - legs are 73200 of hips 3815 and both legs,
        a torso 76382 of torso 3814, arms and hands - so it is listed once, under 3815 or 3814,
        not again under each leg or arm the print goes on."""
        return [self.el.parts[0].design if self.el.parts else self.el.design]

    @property
    def designs(self) -> list[str]:
        """Every number it goes by: the assembly's and each part's."""
        return list(dict.fromkeys([self.el.design, *(p.design for p in self.el.parts)]))


def _by_mould(stamp: tuple) -> tuple[dict, dict]:
    with _build_lock:
        return _by_mould_built(stamp)


@lru_cache(maxsize=2)
def _by_mould_built(stamp: tuple) -> tuple[dict, dict]:
    elements: dict[str, IndexedElement] = {}
    for sku, entry in _index(stamp).items():
        for row in entry.get("elements", ()):
            el = unpack(row)
            ie = elements.get(el.key)
            if ie is None:
                ie = elements[el.key] = IndexedElement(el, {})
            ie.sets[sku] = ie.sets.get(sku, 0) + el.count
    moulds: dict[str, list[IndexedElement]] = {}
    for ie in elements.values():
        for m in ie.moulds:
            if m:
                moulds.setdefault(m, []).append(ie)
    return elements, moulds


def indexed_elements() -> dict[str, IndexedElement]:
    """Element key -> the element and the sets it is in, over the whole index."""
    return _by_mould(_index_stamp())[0]


def mould_elements(mould: str) -> list[IndexedElement]:
    """Every element (each colour, each print) found under a design."""
    return _by_mould(_index_stamp())[1].get(mould, [])


def texture_elements(wait: bool = True) -> dict[str, str]:
    """Decoration texture (file name without .png, lower case) -> the element it prints, from the
    part index. wait=False: {} until the look-up has been built once (the start-up warm-up builds it)."""
    stamp = _index_stamp()
    if not wait and _tex_els_ready.get("stamp") != stamp:
        return {}
    out = _texture_elements(stamp)
    _tex_els_ready["stamp"] = stamp
    return out


_tex_els_ready: dict = {}


@lru_cache(maxsize=2)
def _texture_elements(stamp: tuple) -> dict[str, str]:
    els = catalog().elements
    out: dict[str, str] = {}
    for ie in _by_mould(stamp)[0].values():
        e = ie.el
        if not e.element:
            continue
        for p in e.parts:
            for tex, _rev, _surface in p.decoration:
                k = tex.lower()
                # an element the catalogue knows the Rebrickable part of goes first
                if k not in out or (not els.get(out[k], {}).get("part") and els.get(e.element, {}).get("part")):
                    out[k] = e.element
    return out


def texture_moulds(wait: bool = True) -> dict[str, dict[str, set[str]]]:
    """Decoration texture (file name without .png, lower case) -> {mould: the revisions of it the
    part index has the print on}. wait=False: {} until texture_elements has been built once."""
    stamp = _index_stamp()
    if not wait and _tex_els_ready.get("stamp") != stamp:
        return {}
    return _texture_moulds(stamp)


@lru_cache(maxsize=2)
def _texture_moulds(stamp: tuple) -> dict[str, dict[str, set[str]]]:
    out: dict[str, dict[str, set[str]]] = {}
    for ie in _by_mould(stamp)[0].values():
        for p in ie.el.parts:
            for tex, _rev, _surface in p.decoration:
                if p.revision:
                    out.setdefault(tex.lower(), {}).setdefault(p.design, set()).add(p.revision)
    return out


def design_moulds() -> dict[str, list[str]]:
    """Texture design ID -> the moulds the part index has its prints on, the one with most first.
    Unlike texture_designs it covers every set, not only those fetched."""
    return _design_moulds(_index_stamp())


@lru_cache(maxsize=2)
def _design_moulds(stamp: tuple) -> dict[str, list[str]]:
    count: dict[str, dict[str, int]] = {}
    for ie in _by_mould(stamp)[0].values():
        for p in ie.el.parts:
            for design in {m.group(1) for tex, _rev, _surface in p.decoration if (m := re.match(r"\d+_\d+_VME_(\d+)_", tex, re.I))}:
                on = count.setdefault(design, {})
                on[p.design] = on.get(p.design, 0) + 1
    return {d: sorted(on, key=lambda m: -on[m]) for d, on in count.items()}


def rb_base(part: str) -> str:
    """Rebrickable's number for a print without its print: 3626cpr1234 -> 3626c, 973pat01 -> 973."""
    return re.sub(r"(?:pr|pat|pb)\d.*$", "", part or "")


def mould_number(part: str) -> str:
    """A Rebrickable part as LEGO numbers its mould: 3626cpr1234 -> 3626, 3001 -> 3001."""
    m = re.fullmatch(r"(\d+)[a-e]?", rb_base(part))
    return m.group(1) if m else rb_base(part)


@lru_cache(maxsize=1)
def _prints_of(stamp: int) -> dict[str, tuple[str, ...]]:
    """Rebrickable base part -> its prints and patterns (relationships P and T)."""
    out: dict[str, list[str]] = {}
    for r in _csv("part_relationships"):
        if r["rel_type"] in ("P", "T"):
            out.setdefault(r["parent_part_num"], []).append(r["child_part_num"])
    return {k: tuple(v) for k, v in out.items()}


@lru_cache(maxsize=1)
def _elements_by_part(stamp: int) -> dict[str, tuple[str, ...]]:
    out: dict[str, list[dict]] = {}
    for r in _csv("elements"):
        out.setdefault(r["part_num"], []).append(r["element_id"])
    return {k: tuple(v) for k, v in out.items()}


def rebrickable_prints(mould: str, parts: set[str] = frozenset()) -> list[dict]:
    """Every print Rebrickable knows of a mould, from its free CSV dumps:
    [{"part", "name", "elements": [element id, ...]}]. Rebrickable has no decoration ids
    (an element's design_id is LEGO's number for the whole printed part), so a print is
    tied to the Builder app's by its element ids. parts: Rebrickable numbers already known
    for the mould (from its elements). [] offline."""
    try:
        stamp = int(time.time() // CATALOG_MAX_AGE)
        prints, by_part, names = _prints_of(stamp), _elements_by_part(stamp), _part_names(stamp)
    except Exception:  # offline
        return []
    bases = {mould, *(mould + s for s in "abcde"), *map(rb_base, parts)}
    found = {c for b in bases for c in prints.get(b, ())}
    return [{"part": p, "name": names.get(p, ""), "elements": list(by_part.get(p, ()))} for p in sorted(found)]


# LDraw names a print "<part> with <description> Pattern" ("Minifig Torso with White Shirt
# and Jacket Pattern"), close to Rebrickable's "<part> with <description> Print", but without the
# part's own colour, the torso's arms and hands, or [Solid Stud], in title case, and "Grey".
_SMALL = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with", "without"}
_BASES = ("Minifig Head", "Minidoll Head", "Minidoll Torso", "Minifig Torso", "Torso", "Hips", "Head")


def ldraw_case(text: str) -> str:
    """Title case as LDraw writes it: every word capitalised but the small ones, Grey not Gray."""
    words = text.split(" ")
    out = []
    for i, w in enumerate(words):
        if w and (i == 0 or w.lower() not in _SMALL) and w[0].islower():
            w = w[0].upper() + w[1:]
        out.append(w)
    return re.sub(r"\bGray\b", "Grey", " ".join(out))


def print_description(name: str, base: str = "") -> str:
    """What a print shows, from Rebrickable's name of the printed part, for an LDraw title:
    "Hips and Dark Tan Legs with Reddish brown Belt, Silver Belt Buckle Print" ->
    "Reddish Brown Belt, Silver Belt Buckle"; "Torso, Shirt with Pockets Print, Tan Arms, Yellow
    Hands" -> "Shirt with Pockets". base: Rebrickable's name of the plain part. "" when it says none."""
    s = re.sub(r"\s*\[[^\]]*\]", "", name or "").strip()
    s = re.sub(r"\s+(?:Print|Pattern)\b.*$", "", s)  # and the torso's arms and hands after it
    s = re.sub(r"(?:,\s*[^,]*\b(?:Arms?|Hands?)\b[^,]*)+$", "", s)  # ... when there is no "Print"
    b = re.sub(r"\s*\[[^\]]*\]", "", base or "").strip()
    rest = next((s[len(pre):] for pre in (b, *_BASES) if pre and s.lower().startswith(pre.lower())), None)
    if rest is None:
        rest = s.split(" with ", 1)[1] if " with " in s else ""
    rest = re.sub(r"^(?:\s*(?:Special|Modified|Dual Molded Arms)\s*,)+", "", rest.lstrip(" ,:-")).lstrip(" ,")
    if rest.lower().startswith("with "):
        rest = rest[5:]
    elif re.match(r"(?:and|Girl|Boy)\b", rest) and " with " in rest:  # Hips and Red Legs with ...
        rest = rest.split(" with ", 1)[1]
    return ldraw_case(rest.strip(" ,"))


def _decoration_names(stamp: tuple, cat_stamp: int) -> dict[str, str]:
    els = catalog().elements
    out: dict[str, str] = {}
    for ie in _by_mould(stamp)[0].values():
        e = ie.el
        if e.decoration and e.decoration not in out:
            info = els.get(e.element, {})
            if info.get("name"):
                out[e.decoration] = print_description(info["name"], part_name(rb_base(info.get("part", ""))))
    return {k: v for k, v in out.items() if v}


_decoration_names = lru_cache(maxsize=2)(_decoration_names)


_names_ready: dict = {}  # the stamps _decoration_names has been built for


@lru_cache(maxsize=2)
def _decoration_words(stamp: tuple, cat_stamp: int) -> dict[str, str]:
    cat = catalog()
    words: dict[str, set] = {}
    for ie in _by_mould(stamp)[0].values():
        e = ie.el
        if not e.decoration:
            continue
        w = words.setdefault(e.decoration, set())
        info = cat.elements.get(e.element, {})
        w.update(x for x in (e.element, info.get("name"), info.get("part")) if x)
        for sku in ie.sets:
            w.update(x for x in (sku, cat.sets.get(sku, {}).get("name")) if x)
    return {d: " ".join(sorted(w)).lower() for d, w in words.items()}


_words_ready: dict = {}


def term_hit(term: str, head: str, more: str) -> bool:
    """Whether a searched word is in a thing's own name or number (head: any part of it, so
    the list follows the typing) or in what is known of it (more). In more a number counts only
    whole: 3626 finds 3626c and 3626cpr12, not element 4136260 or set 36260."""
    if term in head:
        return True
    if term not in more:
        return False
    return not term.isdigit() or re.search(rf"(?<!\d){term}(?!\d)", more) is not None


@lru_cache(maxsize=2)
def _set_words(stamp: tuple, cat_stamp: int) -> dict[str, str]:
    els = catalog().elements
    words: dict[str, set] = {}
    for ie in _by_mould(stamp)[0].values():
        e = ie.el
        info = els.get(e.element, {})
        w = " ".join(x for x in (e.element, *ie.designs, e.decoration, info.get("name"), info.get("part")) if x).lower()
        for sku in ie.sets:
            words.setdefault(sku, set()).add(w)
    return {k: "\n".join(sorted(v)) for k, v in words.items()}


_set_words_ready: dict = {}


def set_words(wait: bool = True) -> dict[str, str]:
    """Set number -> what the part index knows is in it, lower-case, for the set search: each
    element's number, designs, decoration, Rebrickable name and part. {} with wait=False while
    that is still being worked out."""
    key = (_index_stamp(), int(time.time() // CATALOG_MAX_AGE))
    if not wait and key not in _set_words_ready:
        return {}
    try:
        with _build_lock:
            words = _set_words(*key)
        _set_words_ready[key] = True
        return words
    except Exception:  # offline: no names
        return {}


def decoration_words(wait: bool = True) -> dict[str, str]:
    """Decoration -> what the part index knows of it, lower-case, for the Library's search: the
    elements that carry it (numbers, Rebrickable names and parts) and the sets they are in
    (numbers and names). {} with wait=False while that is still being worked out."""
    key = (_index_stamp(), int(time.time() // CATALOG_MAX_AGE))
    if not wait and key not in _words_ready:
        return {}
    try:
        with _build_lock:
            words = _decoration_words(*key)
        _words_ready[key] = True
        return words
    except Exception:  # offline: no names
        return {}


def decoration_description(deco: str, wait: bool = True) -> str:
    """The LDraw description of a Builder app decoration, from the element that carries it in
    the part index: "Reddish Brown Belt, Silver Belt Buckle". "" when no indexed element has it,
    and with wait=False also while the names are still being worked out (lists never wait)."""
    key = (_index_stamp(), int(time.time() // CATALOG_MAX_AGE))
    if not wait and key not in _names_ready:
        return ""
    try:
        with _build_lock:
            names = _decoration_names(*key)
        _names_ready[key] = True
        return names.get(deco, "")
    except Exception:  # offline: no names
        return ""


def ldraw_dims(title: str) -> str:
    """LDraw pads the numbers of a part's size to two places: "Tile  1 x  2", "Brick  1 x  2 x  2"."""
    def pad(m):
        return " " + " x ".join(n if len(n.split(".")[0]) > 1 else " " + n for n in re.split(r"\s*x\s*", m.group(1)))
    return re.sub(r"\s*(\d+(?:\.\d+)?(?:\s*x\s*\d+(?:\.\d+)?)+)", pad, title).strip()


def pattern_title(base: str, deco: str) -> str:
    """A printed part's LDraw title: "Minifig Torso with White Shirt and Jacket Pattern", from what
    the part index knows of the decoration, else "<part> with Pattern <decoration>"."""
    desc = decoration_description(deco)
    return f"{ldraw_dims(base)} with {desc} Pattern" if desc else f"{ldraw_dims(base)} with Pattern {deco}"


# -- which elements the LDraw library has -----------------------------------
# Rebrickable part number -> the LDraw part the library has for it ("" for none), for every
# part in the index, kept in cache/ldraw_parts.json. Worked out once in the background
# (Rebrickable's LDraw ids, 100 parts a request when connected, then the library's own
# files), after that only for parts new to the index, and again for the misses when the
# library changes, Rebrickable gets connected, or a week has passed.
LDRAW_RECHECK = 7 * 24 * 3600
_ldraw_lock = threading.Lock()
_ldraw: dict = {}


def _ldraw_path() -> str:
    return os.path.join(root(), "cache", "ldraw_parts.json")


def _library_stamp() -> tuple[str, float]:
    """(the library, when it or its unofficial parts last changed)."""
    from . import library
    lib = config.ldraw_dir() or ""
    try:
        return lib, library.stamp()
    except OSError:
        return lib, 0.0


def ldraw_parts() -> dict[str, str]:
    """Rebrickable part -> LDraw part ("" when the library has none), as far as worked out."""
    with _ldraw_lock:
        if not _ldraw:
            try:
                with open(_ldraw_path(), encoding="utf-8") as f:
                    _ldraw.update(json.load(f))
            except (OSError, ValueError):
                pass
            _ldraw.setdefault("parts", {})
        lib, _ = _library_stamp()
        if _ldraw.get("lib") not in (None, lib):  # another library: start over
            _ldraw.clear()
            _ldraw.update(parts={}, lib=lib)
        return _ldraw["parts"]


def index_parts() -> set[str]:
    """Every Rebrickable part number of the index's elements."""
    els = catalog().elements
    return {els[e.element]["part"] for e in (ie.el for ie in indexed_elements().values())
            if e.element in els and els[e.element].get("part")}


def update_ldraw_parts(delay: float = 1.0, step=None) -> int:
    """Work out the LDraw part of every index part not done yet (and of the misses due a new
    look); returns how many. delay: seconds between Rebrickable requests."""
    from . import rebrickable
    have = ldraw_parts()
    lib, mtime = _library_stamp()
    if not lib:
        return 0
    connected = rebrickable.connected()
    redo = (time.time() - _ldraw.get("checked", 0) > LDRAW_RECHECK or _ldraw.get("lib_mtime") != mtime
            or (connected and not _ldraw.get("connected")))
    todo = sorted(p for p in index_parts() if p not in have or (redo and not have[p]))
    for i in range(0, len(todo), rebrickable.BATCH):
        chunk = todo[i:i + rebrickable.BATCH]
        if step:
            step(i, len(todo))
        try:
            if connected and rebrickable.prefetch(chunk) and delay:
                time.sleep(delay)  # one request a second, as Rebrickable asks
        except Exception as e:  # offline or the key refused: the library's own files still answer
            print(f"Rebrickable lookup failed: {e}", file=sys.stderr)
            connected = False
        found = {p: rebrickable.library_part(p) or "" for p in chunk}
        with _ldraw_lock:
            have.update(found)
    with _ldraw_lock:
        _ldraw.update(lib=lib, lib_mtime=mtime, connected=connected, checked=time.time() if todo or redo else
                      _ldraw.get("checked", time.time()))
        if todo or redo:
            tmp = _ldraw_path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(_ldraw, f, separators=(",", ":"))
            os.replace(tmp, _ldraw_path())
    return len(todo)


def forget_ldraw_misses() -> None:
    """The parts the library had none for are looked up again when next asked (new parts came)."""
    have = ldraw_parts()
    with _ldraw_lock:
        for p in [p for p, v in have.items() if not v]:
            del have[p]


def remember_ldraw(found: dict[str, str]) -> None:
    """Answers worked out elsewhere (the lists' own look-ups), kept for next time."""
    have = ldraw_parts()
    with _ldraw_lock:
        have.update({p: v or "" for p, v in found.items()})


def super_design(mould: str) -> str:
    """The number textures name a mould by: 3626 -> 11003626 (VME_11003626_2DP_Front_1)."""
    return f"11{int(mould):06d}" if mould.isdigit() else mould


def mould_name(mould: str, ies: list[IndexedElement] | None = None, els: dict | None = None) -> str:
    """Rebrickable's name for a design, else the name of the part its elements are prints of
    (1576 is only catalogued as 1576pr0154 and its siblings)."""
    name = part_name(mould)
    if name:
        return name
    els = catalog().elements if els is None else els
    for ie in mould_elements(mould) if ies is None else ies:
        base = rb_base(els.get(ie.el.element, {}).get("part", ""))
        if base and (name := part_name(base)):
            return name
    return ""


def search_moulds(term: str, printed: str = "all") -> list[dict]:
    """Designs in the index by number or name (Rebrickable's), and the ones whose
    elements' names match: [{"mould", "name", "elements", "printed", "sets"}]. Every
    design when term is empty, the ones with the most prints first. printed is the
    picker's Printed filter: "only" designs with a printed element, "hide" ones with a plain one."""
    term = term.strip().lower()
    terms = term.split()  # every word, in any order
    out = []
    ldraw = ldraw_parts()
    for row, texts, parts in _mould_rows(_index_stamp(), int(time.time() // CATALOG_MAX_AGE)):
        if printed == "only" and not row["printed"] or printed == "hide" and row["elements"] == row["printed"]:
            continue
        head = f"{row['mould']} {row['name']}".lower()
        own = all(t in head for t in terms)
        # a design is found by one of its elements having every word, not by words spread over
        # several, and only by the elements the Printed filter shows
        hits = sum(1 for dec, text in texts if (printed == "all" or dec == (printed == "only"))
                   and (own or matches(terms, head, text)))
        if hits:
            out.append({**row, "in_ldraw": sum(1 for p in parts if ldraw.get(p)), "_head": own,
                        **({"hits": hits} if terms and not own else {})})
    # the part itself by number, then by its own name, before parts found by what they carry
    out.sort(key=lambda r: (r["mould"] != term, not r["mould"].startswith(term), not r.pop("_head"),
                            -r["printed"], -r["sets"]))
    return out


@lru_cache(maxsize=2)
def _mould_rows(stamp: tuple, cat_stamp: int) -> list[tuple[dict, list, list]]:
    """Each design's row for the part search, worked out once per index: (row, each element's
    (printed, what the search looks in: element_words), each element's Rebrickable part)."""
    _, moulds = _by_mould(stamp)
    cat = catalog()
    els = cat.elements
    rows = []
    set_names = {s: (info.get("name") or "").lower() for s, info in cat.sets.items()}
    for m, ies in moulds.items():
        pic = next((ie.el.element for ie in ies if ie.el.decorated and ie.el.element), "") or next(
            (ie.el.element for ie in ies if ie.el.element), "")
        others = sorted({d for ie in ies for d in ie.designs[1:] if d != m and d != ie.el.design})
        row = {"mould": m, "name": mould_name(m, ies, els), "element": pic, "elements": len(ies), "with": others[:6],
               "printed": sum(1 for ie in ies if ie.el.decorated), "sets": len({s for ie in ies for s in ie.sets})}
        rows.append((row, [(ie.el.decorated, element_words(ie, els, set_names)) for ie in ies],
                     [els[ie.el.element]["part"] for ie in ies if els.get(ie.el.element, {}).get("part")]))
    return rows


def element_words(ie: IndexedElement, els: dict, set_names: dict) -> str:
    """What the part search looks in for one element, lower-case: every number it goes by, its
    element and decoration ids, Rebrickable name and part, and the sets it is in (numbers, names)."""
    info = els.get(ie.el.element, {})
    words = [*ie.designs, ie.el.element, ie.el.decoration, info.get("name"), info.get("part")]
    for s in ie.sets:
        words += [s, set_names.get(s)]
    return "\n".join(w for w in words if w).lower()


def matches(terms: list[str], head: str, more: str) -> bool:
    """Every searched word is in head or more (see term_hit)."""
    return all(term_hit(t, head, more) for t in terms)


# -- command line ----------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="tex2ldraw.builder_app", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sets", help="list sets with 3D instructions")
    s.add_argument("--q", default="", help="only sets whose number or name contains this")
    s = sub.add_parser("parts", help="list a set's elements")
    s.add_argument("sku")
    s.add_argument("--decorated", action="store_true", help="only printed elements")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("fetch", help="download and convert a set's elements")
    s.add_argument("sku")
    s.add_argument("elements", nargs="*", help="element ids (default: every decorated element)")
    s.add_argument("--all", action="store_true", help="plain elements too")
    s.add_argument("--stickers", action="store_true", help="the set's sticker sheets too")
    s = sub.add_parser("stickers", help="list a set's sticker sheets and where each sticker goes")
    s.add_argument("sku")
    s = sub.add_parser("crawl", help="index every set's elements, for the part search (resumable)")
    s.add_argument("skus", nargs="*", help="only these sets (default: every set not indexed yet)")
    s.add_argument("--limit", type=int, default=0, help="at most this many sets")
    s.add_argument("--delay", type=float, nargs=2, default=CRAWL_DELAY, metavar=("MIN", "MAX"),
                   help="seconds to wait after each download, picked at random between the two")
    s.add_argument("--ship", action="store_true", help="then write the whole index to data/builder_parts.json.gz")
    s = sub.add_parser("brick", help="download one mould (and optionally a decoration) by id")
    s.add_argument("design", help="design id, optionally with ;revision (e.g. 3626;N)")
    s.add_argument("--deco", help="decoration brief id, optionally with ;revision")
    for s in sub.choices.values():
        if s.prog.split()[-1] in ("fetch", "brick"):
            s.add_argument("--overwrite", action="store_true")
            s.add_argument("--no-studs", action="store_true", help="leave out the generated studs")
    a = ap.parse_args(argv)

    if a.cmd == "sets":
        sets = catalog().sets
        q = a.q.lower()
        found = [k for k in skus() if q in k or q in sets.get(k, {}).get("name", "").lower()]
        for k in found:
            i = sets.get(k)
            print(f"{k:>8}  {i['name']} ({i['year']}, {i['theme']})" if i else f"{k:>8}")
        print(f"{len(found)} sets", file=sys.stderr)
        return
    if a.cmd == "parts":
        els = [e for e in set_elements(a.sku) if e.decorated or not a.decorated]
        if a.json:
            print(json.dumps([element_dict(e) for e in els], indent=1))
            return
        cat = catalog()
        for e in els:
            parts = " + ".join(f"{p.design};{p.revision}/c{p.material}" for p in e.parts)
            deco = f"  deco {e.decoration};{e.decoration_rev}" if e.decorated else ""
            info = cat.elements.get(e.element)
            name = f"  {info['name']} ({info['color']})" if info else ""
            print(f"{e.element or '-':>8}  {e.count:>3}x  {e.design};{e.revision}  [{parts}]{deco}{name}")
        print(f"{len(els)} elements", file=sys.stderr)
        return
    if a.cmd == "stickers":
        cat = catalog()
        for sh in set_stickers(a.sku):
            info = cat.elements.get(sh.element)
            print(f"{sh.element or '-':>8}  sheet {sh.sheet};{sh.revision}  {len(sh.stickers)} stickers, "
                  f"{sh.placements} placed" + (f"  {info['name']}" if info else ""))
            for st in sh.stickers:
                hosts = ", ".join(sorted({f"{p.host_design}/c{p.host_material}" for p in st.placements}))
                print(f"    {st.index:>3}  {st.texture};{st.texture_rev}  shape {st.shape};{st.shape_rev}  "
                      f"{len(st.placements)}x on {hosts or '-'}")
        return
    if a.cmd == "fetch":
        if a.stickers:
            for sh in set_stickers(a.sku):
                r = import_sticker_sheet(a.sku, sh, a.overwrite)
                print(f"sticker sheet {sh.element or sh.sheet}: {len(r['textures'])} stickers -> {r['folder']}"
                      + "".join(f"\n  ! {x}" for x in r["errors"]))
        els = set_elements(a.sku)
        if a.elements:
            els = [e for e in els if e.element in a.elements or e.design in a.elements]
        elif not a.all:
            els = [e for e in els if e.decorated]
        for e in els:
            r = import_element(e, a.overwrite, not a.no_studs)
            print(f"{e.element or e.design}: {len(r['bricks'])} OBJ, {len(r['textures'])} textures"
                  + "".join(f"\n  ! {x}" for x in r["errors"]))
        print(f"-> {root()}")
        return
    if a.cmd == "crawl":
        t0 = time.time()

        def step(i, n, sku):
            left = (time.time() - t0) / i * (n - i) if i else 0
            print(f"{i + 1}/{n}  {sku}" + (f"  (~{left / 60:.0f} min left)" if i else ""), file=sys.stderr, flush=True)
        n = crawl(a.skus or None, tuple(a.delay), a.limit, step)
        print(f"{n} sets indexed, {len(indexed_skus())} of {len(skus())} in the index -> {index_dir()}")
        if a.ship:
            print(f"{ship_index()} sets -> {PARTS_DATA}")
        return
    if a.cmd == "brick":
        design, rev = split_rev(a.design)
        r = import_brick(design, rev, a.overwrite, not a.no_studs)
        print(f"{design};{r['revision']} {r['name']}: {r['obj']}  meshes {', '.join(r['meshes'])}; {r['studs']} studs")
        if a.deco:
            d, dr = split_rev(a.deco)
            for t in import_decoration(d, dr, a.overwrite):
                print("  " + os.path.join(textures_dir(), t))


if __name__ == "__main__":
    main()
