"""Prints from Lego Digital Designer's unpacked parts database (its `db` folder).

    python -m tex2ldraw.ldd designs [--q head]            designs that have prints
    python -m tex2ldraw.ldd import 3626 [DECO ...] [--all] write a design's OBJ and textures

LDD keeps, under %APPDATA%\\LEGO Company\\LEGO Digital Designer\\db:

- `Primitives/LOD0/<design>.g` -- the plain mould, and `.g1`, `.g2`... the
  surfaces a print can go on. Little-endian: `"10GB"`, u32 vertex count, u32
  index count, u32 flags, then positions, normals, UVs (only when
  `flags & 3 == 3`: a `.g` shell has none, its `.gN` surfaces do) and the
  triangle indices. Trailing edge/outline data is ignored. Units are LDD's
  centimetres with Y up, as the Builder app's bundles; V is stored upside down.
  Flags bit 2 marks the flexible parts (hoses and belts), whose bone data this
  does not read.
- `DecorationMapping.xml` -- `<Mapping decorationID designID surfaceID/>`: which
  print goes on which surface of which mould.
- `Decorations/<decorationID>.png` -- one texture per print.
- `Primitives/<design>.xml` -- the mould's name, the numbers it is also known by,
  and the stud grid the studs are drawn from, the same XML the Builder app ships.

Output follows the GeomDump layout the rest of tex2ldraw reads, under
`<output folder>/ldd/` (config.ldd_out_dir): `GeomDump/OBJ/ldd-<design>.obj` in
metres with objects named like the textures, and the textures as PNG.

A design's OBJ holds every surface the mould has, printed or not, so it is the
same file whichever prints are picked; importing one print and later another on
a different surface cannot leave a stale OBJ behind.

LDD prints get the texture design ID `19` + the design (`3626` -> `19003626`),
which keeps them apart from the Builder app's `1100...` moulds and from the
hand-tuned surfaces in lego_parts.SPECS.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from string import capwords
from xml.sax.saxutils import unescape
from functools import lru_cache
from typing import Collection, Iterable

import numpy as np

from . import config
from .builder_app import Mesh, meshes_obj, stud_mesh, stud_positions, write_once

MAGIC = b"10GB"
UV = 0x03        # flags & UV == UV: the vertices carry texture coordinates
FLEXIBLE = 0x04  # bones instead of a plain mesh
PREFIX = "19"    # texture design IDs: 19 + the design, zero-padded to six


# -- folders ---------------------------------------------------------------
def db_dir() -> str:
    return config.ldd_dir()


def root() -> str:
    return config.ldd_out_dir()


def textures_dir() -> str:
    return os.path.join(root(), "textures")


def textures_dirs() -> list[str]:
    """textures_dir, then the ones of older download folders (config.old_download_dirs), read only."""
    return [textures_dir(), *(os.path.join(d, "textures") for d in config.old_download_dirs("ldd"))]


def geomdump_dir() -> str:
    return os.path.join(root(), "GeomDump")


def mapping_path() -> str:
    return os.path.join(db_dir(), "DecorationMapping.xml")


def _lod() -> str:
    return os.path.join(db_dir(), "Primitives", "LOD0")


def _primitive_xml(design: str) -> str:
    return os.path.join(db_dir(), "Primitives", f"{design}.xml")


def _decoration_png(deco: str) -> str:
    return os.path.join(db_dir(), "Decorations", f"{deco}.png")


def available() -> bool:
    """The db folder is set and holds a decoration mapping."""
    return bool(db_dir()) and os.path.isfile(mapping_path())


# -- names ------------------------------------------------------------------
def design_id(design: str) -> str:
    """The texture design ID of an LDD design: "3626" -> "19003626"."""
    return PREFIX + f"{int(design):06d}"


def design_of(design_id: str) -> str | None:
    """The LDD design a texture design ID names, None when it is not an LDD one."""
    if len(design_id) == 8 and design_id.startswith(PREFIX) and design_id.isdigit():
        return str(int(design_id[2:]))
    return None


def obj_stem(design: str) -> str:
    return f"ldd-{design}"


def surface_object(design: str, surface: int) -> str:
    """The OBJ object (and texture) name of one printed surface."""
    return f"VME_{design_id(design)}_LDD_Surface{surface}_1"


def texture_name(deco: str, design: str, surface: int) -> str:
    """The texture file name, in the form batch.NAME_RE reads: face "Surface<n>"."""
    return f"{deco}_0_{surface_object(design, surface)}.png"


def obj_file(design: str) -> str:
    return os.path.join(geomdump_dir(), "OBJ", f"{obj_stem(design)}.obj")


def xml_file(design: str) -> str:
    """Where the mould's primitive XML is copied, so aliases survive without the db folder."""
    return os.path.join(geomdump_dir(), "LDD", f"{design}.xml")


# -- meshes -----------------------------------------------------------------
def _header(path: str) -> tuple[int, int, int] | None:
    """(vertices, indices, flags) of a primitive mesh; None when it is missing or is not one."""
    try:
        with open(path, "rb") as f:
            head = f.read(16)
    except OSError:
        return None
    return struct.unpack_from("<3I", head, 4) if len(head) == 16 and head[:4] == MAGIC else None


def read_g(path: str, name: str = "") -> Mesh | None:
    """One primitive mesh, with its UVs flipped to the OBJ's V, or None for a flexible part."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 16 or data[:4] != MAGIC:
        raise ValueError(f"{path}: not an LDD primitive mesh")
    vc, ic, flags = struct.unpack_from("<3I", data, 4)
    if flags & FLEXIBLE:
        return None
    v = np.frombuffer(data, "<f4", vc * 3, 16).reshape(-1, 3).astype(float)
    at = 16 + vc * 24  # past the positions and the normals, which are not needed
    if flags & UV == UV:
        uv = np.frombuffer(data, "<f4", vc * 2, at).reshape(-1, 2).astype(float)
        vt = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]])
        at += vc * 8
    else:
        vt = np.zeros((vc, 2))
    f = np.frombuffer(data, "<u4", ic, at).reshape(-1, 3).astype(int)
    return Mesh(name or os.path.splitext(os.path.basename(path))[0], v, vt, f)


# -- the catalogue ----------------------------------------------------------
@dataclass
class Design:
    design: str                          # LDD design number, "3626"
    name: str                            # "MINI HEAD"
    aliases: list[str] = field(default_factory=list)   # the numbers it is also known by
    surfaces: list[int] = field(default_factory=list)  # every .gN it has, printed or not
    decos: list[tuple[str, int]] = field(default_factory=list)  # (decoration, surface), both on disk

    @property
    def id(self) -> str:
        return design_id(self.design)

    @property
    def title(self) -> str:
        """Its name as a part title, Rebrickable's where it has one (see part_title)."""
        return part_title(self.design, self.name, self.aliases)


def annotations(path: str) -> tuple[str, list[str]]:
    """(name, aliases) from a primitive XML's <Annotations>, read without parsing the whole file."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(2048)
    except OSError:
        return "", []
    name = re.search(r'designname="([^"]*)"', head)
    alias = re.search(r'aliases="([^"]*)"', head)
    return (unescape(name.group(1), {"&apos;": "'", "&quot;": '"'}) if name else ""), \
        [a for a in (alias.group(1).split(";") if alias else []) if a.isdigit()]


def designs() -> dict[str, Design]:
    """Every design with a print that can actually be imported, by design number.

    A decoration is kept only when its PNG, the mould's shell and the surface mesh
    carrying its UVs are all there: the mapping names 144 surfaces LDD does not ship.
    """
    try:
        stamp = os.path.getmtime(mapping_path())
    except OSError:
        return {}
    return _designs(db_dir(), stamp)


@lru_cache(maxsize=2)
def _designs(db: str, _stamp: float) -> dict[str, Design]:
    mapped: dict[str, list[tuple[str, int]]] = {}
    for m in ET.parse(os.path.join(db, "DecorationMapping.xml")).getroot().iter("Mapping"):
        design, deco, surface = m.get("designID") or "", m.get("decorationID") or "", m.get("surfaceID") or ""
        if design.isdigit() and deco.isdigit() and surface.isdigit():
            mapped.setdefault(design, []).append((deco, int(surface)))
    lod, out = _lod(), {}
    try:
        files = os.listdir(lod)
    except OSError:
        return {}
    surfaces: dict[str, set[int]] = {}
    for fn in files:
        stem, _, ext = fn.partition(".")
        if ext.startswith("g") and ext[1:].isdigit():
            surfaces.setdefault(stem, set()).add(int(ext[1:]))
    for design, decos in sorted(mapped.items(), key=lambda kv: int(kv[0])):
        shell = _header(os.path.join(lod, f"{design}.g"))
        if shell is None or shell[2] & FLEXIBLE:  # an assembly with no mould of its own, or flexible
            continue
        have, printable = [], set()
        for n in sorted(surfaces.get(design, ())):
            head = _header(os.path.join(lod, f"{design}.g{n}"))
            if head is None or head[2] & FLEXIBLE:
                continue
            have.append(n)
            if head[2] & UV == UV:  # without UVs there is nowhere for a print to land
                printable.add(n)
        keep = sorted({(deco, n) for deco, n in decos
                       if n in printable and os.path.isfile(os.path.join(db, "Decorations", f"{deco}.png"))},
                      key=lambda x: (x[1], int(x[0])))
        if not keep:
            continue
        name, aliases = annotations(os.path.join(db, "Primitives", f"{design}.xml"))
        out[design] = Design(design, name, [a for a in aliases if a != design], have, keep)
    return out


def design_of_stem(stem: str) -> str | None:
    """The LDD design an OBJ stem names: "ldd-3626" -> "3626", None for any other stem."""
    design = stem[4:] if stem.startswith("ldd-") else ""
    return design if design.isdigit() else None


def _design(ref: str) -> str | None:
    """The LDD design a texture design ID ("19003626") or an OBJ stem ("ldd-3626") names."""
    return design_of(ref) or design_of_stem(ref)


def _annotations(design: str) -> tuple[str, list[str]]:
    """(name, aliases) of a mould, from the XML copied beside its OBJ so it works with no
    db folder configured, falling back to the db's own for whichever of the two is missing."""
    name, aliases = annotations(xml_file(design))
    if not (name and aliases) and available():
        db_name, db_aliases = annotations(_primitive_xml(design))
        name, aliases = name or db_name, aliases or db_aliases
    return name, aliases


def part_numbers(ref: str) -> tuple[str, ...]:
    """The other part numbers an imported LDD mould is known by (3626 -> 30011, 88475),
    by texture design ID or OBJ stem."""
    design = _design(ref)
    return () if design is None else tuple(a for a in _annotations(design)[1] if a != design)


def pretty(name: str) -> str:
    """An LDD name as a part title: "ADMIRAL'S HAT" -> "Admiral's Hat" (str.title breaks the 's)."""
    return capwords(name.lower())


def part_title(design: str, name: str, aliases: Iterable[str] = ()) -> str:
    """A mould's name as a part title.

    LDD gives moulds a shouty name of its own ("MINI HEAD"), so Rebrickable's real part
    name for the design number, or for any of the numbers the mould is also known by,
    wins where there is one ("Minifig Head"). Offline there are none and LDD's stands.
    """
    from .builder_app import part_name
    return next((t for t in map(part_name, (design, *aliases)) if t), pretty(name))


def design_name(ref: str) -> str:
    """The mould's LDD name by texture design ID or OBJ stem, "" when it is not an LDD one."""
    design = _design(ref)
    return "" if design is None else _annotations(design)[0]


def design_title(ref: str) -> str:
    """The mould's name as a part title, "" when it is not an LDD one."""
    design = _design(ref)
    if design is None:
        return ""
    name, aliases = _annotations(design)
    return part_title(design, name, [a for a in aliases if a != design])


# -- importing ---------------------------------------------------------------
OBJ_VERSION = 2  # the OBJ's layout; an older one is not `have`, so the picker offers it again


def obj_current(design: str) -> bool:
    """The design's OBJ exists and this version of the importer wrote it."""
    try:
        with open(obj_file(design), encoding="utf-8", errors="replace") as f:
            return f" v{OBJ_VERSION} " in f.readline()
    except OSError:
        return False


def have(d: Design) -> bool:
    """The design's OBJ and every one of its textures is already on disk."""
    return obj_current(d.design) and all(
        os.path.isfile(os.path.join(textures_dir(), texture_name(deco, d.design, n))) for deco, n in d.decos)


def whole_shell(shell: Mesh, surfaces: list[Mesh]) -> Mesh:
    """The shell with every surface mesh folded back into it.

    LDD leaves the area a printed surface covers out of the mould's own .g, so on a
    curved mould like a head the shell alone has holes where the prints go. These OBJs
    are read the way the Builder app's dumps are, as a whole mould with the print
    patches lying on top of it: a viewer draws only the patches of the print it is
    showing, and autoparts builds the part's body from the shell. On a flat mould the
    .g already covers the area and the folded-in triangles are coincident, as the
    Builder app's own shells are.
    """
    parts = [shell, *surfaces]
    off = np.cumsum([0, *(len(m.v) for m in parts[:-1])])
    return Mesh(shell.name, np.concatenate([m.v for m in parts]),
                np.concatenate([m.vt for m in parts]),
                np.concatenate([m.f + o for m, o in zip(parts, off)]))


def design_steps(d: Design, decos: Iterable[str] | None = None) -> int:
    """Pieces of work import_design does, for a progress bar: the mould plus each print."""
    want = {x[0] for x in d.decos} if decos is None else {x for x in decos}
    return 1 + sum(1 for deco, _ in d.decos if deco in want)


def import_design(design: str, decos: Iterable[str] | None = None, overwrite: bool = False,
                  studs: bool = True, step=None) -> dict:
    """Write a design's OBJ and its chosen prints' textures (every print when decos is None).

    The OBJ is written every time: it depends on the design alone, so rewriting it
    cannot change it, and an OBJ from an older version of this module is replaced.
    """
    d = designs().get(design)
    if d is None:
        raise LookupError(f"design {design} has no prints in the LDD parts database")
    want = {x for x in decos} if decos is not None else {deco for deco, _ in d.decos}
    errors = [f"decoration {x}: not printed on design {design}, or its texture or surface is missing"
              for x in sorted(want - {deco for deco, _ in d.decos})]
    if step:
        step(f"mould {design}")
    shell = read_g(os.path.join(_lod(), f"{design}.g"), "Shell")
    if shell is None:
        raise LookupError(f"design {design} is flexible: LDD gives it no fixed geometry")
    surfaces = [m for m in (read_g(os.path.join(_lod(), f"{design}.g{n}"), surface_object(design, n))
                            for n in d.surfaces) if m is not None]
    meshes = [whole_shell(shell, surfaces), *surfaces]
    try:
        with open(_primitive_xml(design), encoding="utf-8", errors="replace") as f:
            xml = f.read()
    except OSError:
        xml = ""
    if studs and xml:
        s = stud_mesh(xml, meshes[0].v)
        if s:
            meshes.append(s)
    obj = obj_file(design)
    write_once(obj, meshes_obj(meshes, f"LDD design {design} ({d.name}) v{OBJ_VERSION} "
                                       f"from {mapping_path()}, metres, Y up"), True)
    if xml:
        write_once(xml_file(design), xml, True)
    textures = []
    for deco, n in d.decos:
        if deco not in want:
            continue
        if step:
            step(f"print {deco}")
        name = texture_name(deco, design, n)
        try:
            with open(_decoration_png(deco), "rb") as f:
                write_once(os.path.join(textures_dir(), name), f.read(), overwrite)
        except OSError as e:
            errors.append(f"decoration {deco}: {type(e).__name__}: {e}")
            continue
        textures.append(name)
    return {"element": "", "design": d.id, "decoration": "", "textures": textures, "errors": errors,
            "bricks": [{"design": d.id, "obj": obj, "name": d.name, "meshes": [m.name for m in meshes],
                        "studs": len(stud_positions(xml)) if xml else 0, "written": True}]}


def decoration_png(deco: str) -> str:
    """The print's PNG in the database, for a thumbnail."""
    if not re.fullmatch(r"\d{1,12}", deco or ""):
        raise ValueError(f"bad decoration id {deco!r}")
    return _decoration_png(deco)


def design_dict(d: Design) -> dict:
    """A design as the picker lists it; its prints come from deco_dicts."""
    return {"key": d.design, "design": d.design, "id": d.id, "name": d.name, "title": d.title,
            "aliases": d.aliases, "surfaces": d.surfaces, "count": len(d.decos), "have": have(d)}


MOULD_RE = re.compile(r"^(\d+)[a-z]*")


def print_part(deco: str, moulds: Collection[str]) -> dict:
    """What a print is as a catalogued part, {} when nothing names it.

    LDD numbers a print but never names it. Rebrickable files its elements under LEGO's
    design id, which for a printed part is the print's own number, so the decoration id
    finds the part: 49610 -> 3070bpr0199, "Tile 1 x 1 with Rainbow ... Cloud Print".

    A few decoration ids collide with the design id of some unrelated plain part, so the
    match only counts when the part number's mould is one the print actually goes on. That
    costs nothing real (every true match already agrees) and throws the collisions out,
    which matters more than the names: a wrong one would also claim LDraw has the print.
    """
    from .builder_app import lego_design_elements
    from .rebrickable import library_part
    els = [e for e in lego_design_elements(deco)
           if (m := MOULD_RE.match(e["part"])) and m.group(1) in moulds]
    if not els:
        return {}
    part = els[0]["part"]
    return {"part": part, "name": els[0]["name"],
            "elements": [{"element": e["element"], "color": e["color"]} for e in els],
            "ldraw": library_part(part) or ""}


def deco_dicts(d: Design) -> list[dict]:
    """One entry per print of a design, with the texture it is imported as and, where
    anything names it, what print_part found it to be."""
    folder, moulds = textures_dir(), {d.design, *d.aliases}
    return [{"deco": deco, "surface": n, "texture": texture_name(deco, d.design, n),
             "have": os.path.isfile(os.path.join(folder, texture_name(deco, d.design, n))),
             **print_part(deco, moulds)}
            for deco, n in d.decos]


# -- command line -------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="tex2ldraw.ldd", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("designs", help="list the designs that have prints")
    s.add_argument("--q", default="", help="only designs whose number, name or alias contains this")
    s = sub.add_parser("import", help="write a design's OBJ and its prints' textures")
    s.add_argument("design")
    s.add_argument("decos", nargs="*", help="decoration ids (default: every print on the design)")
    s.add_argument("--all", action="store_true", help="every print, even with ids given")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--no-studs", action="store_true", help="leave out the generated studs")
    a = ap.parse_args(argv)

    if not available():
        print(f"No LDD parts database at {db_dir() or '(not set)'}; set ldd_dir in the settings.", file=sys.stderr)
        return 1
    found = designs()
    if a.cmd == "designs":
        q = a.q.lower()
        hits = [d for d in found.values()
                if q in d.design or q in d.name.lower() or q in d.title.lower()
                or any(q in x for x in d.aliases)]
        for d in hits:
            alias = f"  = {';'.join(d.aliases)}" if d.aliases else ""
            print(f"{d.design:>7} {d.id}  {len(d.decos):>3} prints on surfaces "
                  f"{','.join(str(n) for n in sorted({n for _, n in d.decos}))}  {d.title}{alias}")
        print(f"{len(hits)} designs, {sum(len(d.decos) for d in hits)} prints", file=sys.stderr)
        return 0
    r = import_design(a.design, None if a.all or not a.decos else a.decos, a.overwrite, not a.no_studs)
    b = r["bricks"][0]
    print(f"{a.design} {b['name']}: {b['obj']}  objects {', '.join(b['meshes'])}; {b['studs']} studs")
    for t in r["textures"]:
        print("  " + os.path.join(textures_dir(), t))
    for e in r["errors"]:
        print("  ! " + e, file=sys.stderr)
    return 1 if r["errors"] and not r["textures"] else 0


if __name__ == "__main__":
    sys.exit(main())
