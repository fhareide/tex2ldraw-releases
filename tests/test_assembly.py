"""Minifig slots: placed where LDraw's own shortcuts put the parts."""
import numpy as np
import pytest

from tex2ldraw import assembly
from tex2ldraw.ldraw_lib import find_file


def _placements(name: str) -> dict:
    """part -> [12 numbers] of each type 1 line in an LDraw file."""
    path = find_file(name)
    if path is None:
        pytest.skip(f"{name} is not in the LDraw library")
    out = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            t = line.split()
            if len(t) >= 15 and t[0] == "1":
                out.setdefault(t[14].lower().replace(".dat", ""), []).append([float(v) for v in t[2:14]])
    return out


def test_legs_match_standing_shortcut():
    p = _placements("73200b-f1.dat")
    hips = assembly.BY_ID["hips"].matrix
    for slot in ("hips", "legright", "legleft"):
        s = assembly.BY_ID[slot]
        want = np.array(p[s.part][0])
        want[1] += hips[1]  # the shortcut is in the hips' frame
        assert np.allclose(s.matrix, want)


def test_arms_and_hands_match_torso_shortcut():
    p = _placements("12896.dat")
    for slot in ("armright", "armleft"):
        s = assembly.BY_ID[slot]
        assert np.allclose(s.matrix, p[s.part][0])
    assert np.allclose(assembly.BY_ID["handright"].matrix, p["3820"][0])


def test_slot_for_design():
    assert assembly.slot_for_design("11003815") == "hips"
    assert assembly.slot_for_design("11003816") == "legright"
    assert assembly.slot_for_design("11003814") == "torso"
    assert assembly.slot_for_design("11003626") == "head"
    assert assembly.slot_for_design("11003069") is None
    # headwear is told by name until it is fitted: many moulds share the hat slot
    assert assembly.slot_for_design("11299999", "Hat / Cap Short Curved Bill with Logo") == "hat"
    assert assembly.slot_for_design("11299999", "Minifig Hair Male") == "hat"
    assert assembly.slot_for_design("11299999", "Tile 1 x 2 with Hat Pattern") is None


def test_transform_moves_into_minifig_frame():
    pts = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    out = assembly.transform(pts, assembly.BY_ID["legleft"])
    assert np.allclose(out, [[0, 44, 0], [1, 44, 0]])


def test_hat_sits_where_the_head_does():
    assert assembly.BY_ID["hat"].matrix == assembly.BY_ID["head"].matrix
