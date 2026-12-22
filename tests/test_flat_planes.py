"""The flat stretches of a print on a curved part, where Position can still type LDU."""
from types import SimpleNamespace

import numpy as np


def cell(poly, A):
    return SimpleNamespace(poly=np.asarray(poly, float), affine=np.asarray(A, float), pieces=None)


def test_a_curved_prints_flat_front_has_one_map():
    from tex2ldraw.ui.server import App
    front = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, -10]])  # frame (x, y) -> (x, y, -10)
    # the front in two triangles whose maps differ by a hair (UV noise), and a slanted side
    nudged = front + [[0, 0, 0], [0, 0, 0], [0, 0, 0.001]]
    side = np.array([[1.0, 0, 0], [0, 0.6, 0], [0, 0.8, -10]])
    cells = [cell([[0, 0], [10, 0], [10, 10]], front), cell([[0, 0], [10, 10], [0, 10]], nudged),
             cell([[0, 10], [10, 10], [10, 12]], side)]
    f = np.array([[0, 0], [2, 0], [0, 2.0]])  # a texture px is 2 frame units
    planes = App._flat_planes(cells, f)
    assert len(planes) == 2 and len(planes[0]["polys"]) == 2
    m = np.array(planes[0]["m"])
    assert np.allclose(m @ [3, 4, 1], [6, 8, -10])  # texture px (3, 4) is frame (6, 8)
    assert np.allclose(planes[0]["polys"][0], [[0, 0], [5, 0], [5, 5]])
    # tiny stretches are left out
    assert len(App._flat_planes(cells, f, keep=0.2)) == 1


def test_a_small_facet_is_kept_so_a_point_on_a_heads_chin_has_a_map():
    """releases issue #45: a facet of a head's rounded chin is a sliver of the print, but a point on
    it still needs its map for Position."""
    from tex2ldraw.ui.server import App
    front = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, -10]])
    chin = np.array([[1.0, 0, 0], [0, 0.6, 0], [0, 0.8, -10]])
    cells = [cell([[0, 0], [100, 0], [100, 100], [0, 100]], front), cell([[0, 100], [1, 100], [1, 101]], chin)]
    f = np.array([[0, 0], [1, 0], [0, 1.0]])
    planes = App._flat_planes(cells, f)
    assert len(planes) == 2 and np.allclose(planes[1]["polys"][0], [[0, 100], [1, 100], [1, 101]])
