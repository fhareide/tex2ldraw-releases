"""Hand-edited vectors: the outlines build_mesh traces, passed back to build the faces from."""
import copy
from collections import Counter

import numpy as np
import pytest

from tex2ldraw.colors import load_ldconfig
from tex2ldraw.pipeline import Options, build_mesh, map_vectors, quantize_image
from tex2ldraw.score import mesh_check

from test_pipeline import _draw, _rgba

COLORS = load_ldconfig()


def _draw_meeting(path):
    """Three colours meeting at a point inside the image, plus the usual shapes."""
    from PIL import Image, ImageDraw
    _draw(path)
    im = Image.open(path).convert("RGBA")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 100, 60, 119], fill=_rgba(2))
    d.rectangle([60, 100, 120, 119], fill=_rgba(14))
    d.polygon([(30, 100), (60, 80), (90, 100)], fill=_rgba(1))
    im.save(path)


@pytest.fixture(scope="module")
def traced(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("v") / "x.png")
    _draw_meeting(p)
    opt = Options()
    q = quantize_image(p, opt, COLORS)
    return q, opt, build_mesh(q, opt, COLORS)


def _faces(res):
    return Counter((int(f[0]), tuple(np.round(np.asarray(f[1]), 6).ravel())) for f in res.faces)


def test_vectors_rebuild_the_same_faces(traced):
    q, opt, res = traced
    assert res.vectors["regions"] > 1 and res.vectors["chains"]
    again = build_mesh(q, opt, COLORS, vectors=res.vectors)
    assert again.vector_errors == []
    assert _faces(again) == _faces(res)


def test_vectors_survive_mapping_to_texture_px_and_back(traced):
    q, opt, res = traced
    there = map_vectors(res.vectors, (2.0, 2.0), (-3.0, -1.0))
    back = map_vectors(there, (0.5, 0.5), (1.5, 0.5))
    again = build_mesh(q, opt, COLORS, vectors=back)
    m = mesh_check(again.faces, again.work_w, again.work_h)
    assert m["open_edges"] == 0 and m["area_ratio"] == pytest.approx(1.0, abs=1e-6)


def _junction(vec, w, h):
    """An inner junction: three or more chain ends meeting away from the image border
    (border points may only slide along it, or the print no longer covers the part)."""
    ends = Counter()
    for c in vec["chains"]:
        if not c["closed"]:
            ends[tuple(c["pts"][0])] += 1
            ends[tuple(c["pts"][-1])] += 1
    return next(p for p, n in ends.items() if n >= 3 and 0 < p[0] < w and 0 < p[1] < h)


def test_moving_a_junction_moves_every_chain_end_and_stays_watertight(traced):
    q, opt, res = traced
    vec = copy.deepcopy(res.vectors)
    j = _junction(vec, res.work_w, res.work_h)
    moved = [j[0] + 0.4, j[1] - 0.3]
    for c in vec["chains"]:
        for k in (0, -1):
            if tuple(c["pts"][k]) == j:
                c["pts"][k] = moved
    again = build_mesh(q, opt, COLORS, vectors=vec)
    assert again.vector_errors == []
    m = mesh_check(again.faces, again.work_w, again.work_h)
    assert m["open_edges"] == 0 and m["overused_edges"] == 0
    assert m["area_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_a_self_crossing_edit_is_reported(traced):
    q, opt, res = traced
    vec = copy.deepcopy(res.vectors)
    c = max((c for c in vec["chains"] if c["closed"]), key=lambda c: len(c["pts"]))
    n = len(c["pts"])
    c["pts"][n // 4], c["pts"][3 * n // 4] = c["pts"][3 * n // 4], c["pts"][n // 4]  # a bow tie
    again = build_mesh(q, opt, COLORS, vectors=vec)
    assert again.vector_errors
    assert {c["left"], c["right"]} & set(again.vector_errors)


def test_colour_remap_applies_to_edited_vectors(traced):
    q, opt, res = traced
    red = next(i for i, c in enumerate(q.cluster_codes) if int(c) == 4)
    again = build_mesh(q, Options(remap={red: 2}), COLORS, vectors=res.vectors)
    assert 4 not in again.codes_used and 2 in again.codes_used


def test_an_area_coloured_by_hand_keeps_that_colour(traced):
    """An area given a colour in the Vectors editor or the 3D view (vectors "colours") is that colour,
    whatever its pixels are; the other areas keep theirs."""
    q, opt, res = traced
    red = res.vectors["codes"].index(4)
    vec = {**copy.deepcopy(res.vectors), "colours": {str(red): 1}}
    again, plain = build_mesh(q, opt, COLORS, vectors=vec), build_mesh(q, opt, COLORS, vectors=res.vectors)
    assert plain.vectors["codes"][red] == 4 and again.vectors["codes"][red] == 1
    assert [c for r, c in enumerate(again.vectors["codes"]) if r != red] == [c for r, c in enumerate(plain.vectors["codes"]) if r != red]
    assert 1 in again.codes_used


def test_an_edit_on_warm_caches_builds_what_a_cold_start_does(traced):
    """Regions the edit left alone come from mesh's caches; that must not show in the faces."""
    from tex2ldraw import mesh
    q, opt, res = traced
    vec = copy.deepcopy(res.vectors)
    j = _junction(vec, res.work_w, res.work_h)
    for c in vec["chains"]:
        for k in (0, -1):
            if tuple(c["pts"][k]) == j:
                c["pts"][k] = [j[0] + 0.4, j[1] - 0.3]
    warm = build_mesh(q, opt, COLORS, vectors=vec)
    flat = build_mesh(q, Options(quads=False), COLORS, vectors=vec)
    mesh._region_cache.clear(); mesh._pixel_cache.clear()
    assert _faces(build_mesh(q, opt, COLORS, vectors=vec)) == _faces(warm)
    assert _faces(build_mesh(q, Options(quads=False), COLORS, vectors=vec)) == _faces(flat) != _faces(warm)


def _letter_on_the_edge():
    """A 10 x 10 frame: a triangle (region 1) meeting the bottom edge at one point, (5, 10),
    the background (region 0) going round it and touching itself there."""
    from tex2ldraw.boundary import OUTSIDE, Chain
    ch = lambda pts, l, r: Chain(np.array(pts, float), l, r, False)
    # In this order the background's outline comes along the edge to (5, 10), goes round the
    # letter, then on along the edge: one outline through (5, 10) twice.
    return [ch([(0, 10), (5, 10)], 0, OUTSIDE),
            ch([(5, 10), (3, 4), (5, 4)], 1, 0), ch([(5, 4), (7, 4), (5, 10)], 1, 0),
            ch([(5, 10), (10, 10)], 0, OUTSIDE), ch([(10, 10), (10, 0)], 0, OUTSIDE),
            ch([(10, 0), (0, 0)], 0, OUTSIDE), ch([(0, 0), (0, 10)], 0, OUTSIDE)]


def test_a_region_pinched_at_one_point_is_fine_when_edited():
    from tex2ldraw.mesh import MeshParams, polygons_from_vectors, triangulate
    chains = _letter_on_the_edge()
    assert polygons_from_vectors(chains, 2)[1] == [0]  # one polygon can't touch itself
    polys, bad = polygons_from_vectors(chains, 2, pinch=True)
    assert bad == []
    assert len(polys[0].interiors) == 1  # the letter: a hole touching the outline at (5, 10)
    assert polys[0].area == pytest.approx(88) and polys[1].area == pytest.approx(12)
    faces = triangulate(polys, np.array([15, 4]), MeshParams())
    m = mesh_check(faces, 10, 10)
    assert m["open_edges"] == 0 and m["area_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_pinches_still_report_outlines_that_cross():
    from tex2ldraw.mesh import polygons_from_vectors
    chains = _letter_on_the_edge()
    chains[1].points[1] = (8, 6)  # the letter's left side now crosses its right side
    assert set(polygons_from_vectors(chains, 2, pinch=True)[1]) & {0, 1}


def test_pins_move_with_the_outlines():
    # releases #45: points pinned in the editor are kept as places, mapped as the outlines are
    vec = {"chains": [{"pts": [[1, 2], [3, 4], [1, 2]], "left": 0, "right": 1, "closed": True}], "regions": 2,
           "pins": [[3, 4]]}
    there = map_vectors(vec, (2.0, 2.0), (-3.0, -1.0))
    assert there["pins"] == [there["chains"][0]["pts"][1]] == [[3.0, 7.0]]
    assert "pins" not in map_vectors({k: v for k, v in vec.items() if k != "pins"}, (2.0, 2.0), (0, 0))
