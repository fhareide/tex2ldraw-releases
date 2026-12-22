"""What the LEGO side (lego.py) and the rest of the program hand each other: a set's
elements and sticker sheets, a mould's meshes. Plain data, no LEGO addresses or file formats."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np


def split_rev(s: str) -> tuple[str, str]:
    """'3814;T' -> ('3814', 'T')."""
    a, _, b = s.partition(";")
    return a, b


@dataclass
class PartRef:
    design: str
    revision: str
    material: str
    decoration: list[tuple[str, str, str]] = field(default_factory=list)  # (texture, revision, surface)


@dataclass
class Element:
    element: str          # LEGO element id (itemNos), may be ""
    design: str           # the brick's design (an assembly id for minifig parts etc.)
    revision: str
    decoration: str       # decoration brief id, "" when plain
    decoration_rev: str
    parts: list[PartRef]
    count: int = 1

    @property
    def key(self) -> str:
        return self.element or f"{self.design}:{self.decoration}:{','.join(p.material for p in self.parts)}"

    @property
    def decorated(self) -> bool:
        return bool(self.decoration)


def pack(el: Element) -> list:
    return [el.element, el.design, el.revision, el.decoration, el.decoration_rev,
            [[p.design, p.revision, p.material, [list(d) for d in p.decoration]] for p in el.parts], el.count]


def unpack(row: list) -> Element:
    el, design, rev, deco, deco_rev, parts, count = row
    return Element(el, design, rev, deco, deco_rev,
                   [PartRef(d, r, m, [tuple(x) for x in decos]) for d, r, m, decos in parts], count)


@dataclass
class StickerPlacement:
    brick: str          # the sticker <Brick>'s uuid: its placed mesh in the sheet bundle
    host: str           # uuid of the <Part> it is stuck to
    host_design: str
    host_revision: str
    host_material: str
    bone: str           # the sticker's transformation (LDD 'a,...,l')
    host_bone: str
    instructions: str   # building instruction id whose model (and sheet bundle) has it


@dataclass
class Sticker:
    index: int          # its number on the sheet: decoration 107614_2 is sticker 2
    texture: str        # "107614_2"
    texture_rev: str
    shape: str          # the sticker's shape design ("1003571")
    shape_rev: str
    placements: list[StickerPlacement] = field(default_factory=list)


@dataclass
class StickerSheet:
    sheet: str          # stickerSheetId ("1036865")
    revision: str
    element: str        # the sheet's element number (itemNos, "6480908")
    instructions: list[tuple[str, str]] = field(default_factory=list)  # (BI id, BI revision) using it
    stickers: list[Sticker] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"sheet:{self.sheet}"

    @property
    def placements(self) -> int:
        return sum(len(s.placements) for s in self.stickers)


@dataclass
class Mesh:
    name: str
    v: np.ndarray    # (n, 3) LDD units, as the GeomDump OBJs (UnityPy's export frame)
    vt: np.ndarray   # (n, 2)
    f: np.ndarray    # (m, 3) indices into v / vt
    vt1: np.ndarray | None = None  # (n, 2) the second UV set, when it differs from vt


@dataclass
class Brick:
    design: str
    revision: str
    meshes: list[Mesh]
    xml: str
    partinfo: dict
    shell_png: bytes | None = None

    @property
    def decoration_surfaces(self) -> list[str]:
        m = re.search(r'<Decoration faces="([^"]*)"', self.xml)
        return [s for s in (m.group(1).split(",") if m else []) if s]


@dataclass
class SheetBundle:
    textures: dict[str, bytes]   # "107614_2" -> PNG
    shapes: dict[str, Mesh]      # shape design -> flat mesh (LDD units, y = 0)
    placed: dict[str, Mesh]      # sticker <Brick> uuid -> its mesh as stuck, in its Bone's frame
    rotations: dict[int, int]    # sticker number -> degrees (its turn on the printed sheet)
