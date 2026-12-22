"""Areas moved or copied whole in the Vectors editor keep their colour (releases #30)."""
import numpy as np
from shapely.geometry import box

from tex2ldraw.pipeline import _colour_like


def test_a_moved_area_takes_the_colour_of_where_it_came_from():
    codes = np.full((20, 40), 15, np.int32)
    codes[2:8, 2:8] = 4                         # the red square it was
    polys = [box(0, 0, 40, 20), box(22, 2, 28, 8)]  # moved over white
    region_codes = np.array([15, 15], np.int32)
    _colour_like(region_codes, polys, {"1": [[[2, 2], [8, 2], [8, 8], [2, 8]]]}, codes)
    assert region_codes.tolist() == [15, 4]
    # nothing there, or a region that is gone: left as it is
    _colour_like(region_codes, [polys[0], None], {"1": [[[30, 10], [31, 10], [31, 11]]], "7": [[[0, 0], [1, 0], [1, 1]]]}, codes)
    assert region_codes.tolist() == [15, 4]


def test_the_outlines_colours_come_from_move_with_the_vectors():
    from tex2ldraw.pipeline import map_vectors
    v = {"regions": 2, "chains": [{"pts": [[1, 1], [2, 2]], "left": 0, "right": 1}], "like": {"1": [[[0, 0], [2, 0], [2, 2]]]}}
    m = map_vectors(v, (2, 2), (1, 0))
    assert m["chains"][0]["pts"] == [[3, 2], [5, 4]]
    assert m["like"] == {"1": [[[1, 0], [5, 0], [5, 4]]]}
