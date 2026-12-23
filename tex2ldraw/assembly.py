"""Where the parts of a standing minifig go, to show printed parts together in the 3D view.

Positions are in the torso's frame (LDraw units, -Y up), as LDraw's own
shortcuts place them: 12896.dat (torso with arms and hands) for the arms and
hands, 73200b-f1.dat (hips and legs, standing) for the legs, under the torso
at y 32. The head sits on the neck at y -24; hats and hair are modelled around
the head's top in LDraw, so they share its place.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Slot:
    id: str
    label: str
    part: str          # LDraw part drawn when the slot is plain
    matrix: tuple      # LDraw type 1 order: x y z a b c d e f g h i


def _m(*v) -> tuple:
    return tuple(float(x) for x in v)


SLOTS = [
    Slot("head", "Head", "3626c", _m(0, -24, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1)),
    Slot("hat", "Hat / hair", "3901", _m(0, -24, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1)),
    Slot("torso", "Torso", "973", _m(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1)),
    Slot("armright", "Right arm", "3818", _m(-15.552, 9, 0, 0.985, -0.17, 0, 0.17, 0.985, 0, 0, 0, 1)),
    Slot("armleft", "Left arm", "3819", _m(15.552, 9, 0, 0.985, 0.17, 0, -0.17, 0.985, 0, 0, 0, 1)),
    Slot("handright", "Right hand", "3820", _m(-23.6904, 26.774, -9.8982, 0.985, -0.1202, 0.1202,
                                               0.17, 0.6964, -0.6964, 0, 0.707, 0.707)),
    Slot("handleft", "Left hand", "3820", _m(23.6904, 26.774, -9.8982, 0.985, 0.1202, -0.1202,
                                             -0.17, 0.6964, -0.6964, 0, 0.707, 0.707)),
    Slot("hips", "Hips", "3815b", _m(0, 32, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1)),
    Slot("legright", "Right leg", "3816c", _m(0, 44, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1)),
    Slot("legleft", "Left leg", "3817c", _m(0, 44, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1)),
]
BY_ID = {s.id: s for s in SLOTS}
BY_PART = {s.part: s for s in SLOTS}


# Headwear, by the start of its LDraw title ("Minifig Cap with Short Arched Peak") or its
# Rebrickable name ("Hat / Cap Short Curved Bill with ..."): many moulds, one slot.
HEADWEAR = re.compile(r"^(minifig(ure)?,?\s+)?(hat|cap|helmet|hair|headdress|headgear|headwear|hood|crown|tiara|"
                      r"bandana|turban|beanie|bonnet|wig)\b", re.I)


def slot_for_design(design: str | None, name: str | None = None) -> str | None:
    """The slot a printed design fills (11003815 -> "hips"; a cap -> "hat"), None for anything
    not on a minifig. name: the piece's own name, for headwear not fitted yet."""
    from . import autoparts, lego_parts
    from .surfaces import CURVED_PARTS
    entry = CURVED_PARTS.get(design or "")
    if entry:
        slot = BY_PART.get(lego_parts.real_part(entry[0]))
        if slot:
            return slot.id
        report = autoparts.fit_report(design) or {}
        if report.get("chosen") and HEADWEAR.match(autoparts.ldraw_title(report["chosen"])):
            return "hat"
    item = autoparts.items().get(lego_parts.without_rev(design or ""), {}).get("name", "")
    return "hat" if any(n and HEADWEAR.match(n) for n in (name, item)) else None


def matrix4(slot: Slot) -> np.ndarray:
    x, y, z, a, b, c, d, e, f, g, h, i = slot.matrix
    return np.array([[a, b, c, x], [d, e, f, y], [g, h, i, z], [0, 0, 0, 1.0]])


def transform(points: np.ndarray, slot: Slot) -> np.ndarray:
    """Points (..., 3) in the part's frame moved into the minifig's."""
    m = matrix4(slot)
    return points @ m[:3, :3].T + m[:3, 3]
