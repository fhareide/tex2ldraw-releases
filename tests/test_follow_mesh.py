"""Lines that follow the part's mesh (pipeline.follow_mesh): no triangle of the part cut along them."""
import numpy as np
from shapely.geometry import Polygon, box

from tex2ldraw.pipeline import follow_mesh


def halves(x):
    """A 10 x 10 print in two areas meeting at x, the line between them (left 0, right 1)."""
    return [box(0, 0, x, 10), box(x, 0, 10, 10)], [{"pts": [[x, 10], [x, 0]], "left": 0, "right": 1}]


CELLS = [box(0, 0, 5, 10), box(5, 0, 10, 10)]  # the part: two facets meeting at x = 5


def test_a_line_near_the_edge_gives_the_crossed_facet_to_the_side_with_more():
    polys, chains = halves(5.4)
    chains[0]["mesh"] = True
    out, codes = follow_mesh(polys, np.array([1, 2]), chains, CELLS, lambda p: p)
    assert out[0].equals(box(0, 0, 5, 10)) and out[1].equals(box(5, 0, 10, 10))
    assert list(codes) == [1, 2]


def test_the_other_way_round_too():
    polys, chains = halves(4.7)
    chains[0]["mesh"] = True
    out, _ = follow_mesh(polys, np.array([1, 2]), chains, CELLS, lambda p: p)
    assert out[0].equals(box(0, 0, 5, 10)) and out[1].equals(box(5, 0, 10, 10))


def test_a_line_not_switched_on_still_cuts():
    polys, chains = halves(5.4)
    out, _ = follow_mesh(polys, np.array([1, 2]), chains, CELLS, lambda p: p)
    assert out[0].equals(box(0, 0, 5.4, 10))


def test_an_area_inside_the_facet_is_left_alone():
    # a third area (a lace) in the right facet, away from the line: it stays as it was
    polys, chains = halves(5.4)
    lace = box(8, 4, 9, 5)
    polys[1] = polys[1].difference(lace)
    polys.append(lace)
    chains[0]["mesh"] = True
    out, codes = follow_mesh(polys, np.array([1, 2, 3]), chains, CELLS, lambda p: p)
    assert out[2].equals(lace) and abs(out[1].area - (50 - 1)) < 1e-9
    assert out[0].equals(box(0, 0, 5, 10))


def test_the_line_is_placed_into_the_frame_like_the_areas():
    # the chains in texture px, the areas and facets in the frame (x2): the line found there
    polys, chains = halves(2.7)
    chains[0]["mesh"] = True
    big = [box(0, 0, 2 * 2.7, 20), box(2 * 2.7, 0, 20, 20)]
    cells = [box(0, 0, 5, 20), box(5, 0, 20, 20)]
    out, _ = follow_mesh(big, np.array([1, 2]), chains, cells, lambda p: np.asarray(p) * 2)
    assert out[0].equals(box(0, 0, 5, 20))


def test_the_lines_new_points_are_where_the_colours_now_meet():
    from tex2ldraw.pipeline import follow_paths
    # facets meeting along a bent edge: x = 5 up to y = 5, then x = 6
    cells = [Polygon([(0, 0), (5, 0), (5, 5), (6, 5), (6, 10), (0, 10)]),
             Polygon([(5, 0), (10, 0), (10, 10), (6, 10), (6, 5), (5, 5)])]
    polys, chains = halves(5.4)
    chains[0]["mesh"] = True
    out, _ = follow_mesh(polys, np.array([1, 2]), chains, cells, lambda p: np.asarray(p, float))
    got = follow_paths(out, chains, lambda p: np.asarray(p, float), lambda p: p)
    assert got[0] == [[6.0, 10.0], [6.0, 5.0], [5.0, 5.0], [5.0, 0.0]]  # the line's way: top to bottom


def test_a_border_in_pieces_is_joined_from_the_lines_one_end_to_the_other():
    from tex2ldraw.pipeline import follow_paths
    # the left area came out in two pieces (one cut off), so its border with the right one is two
    # stretches: the line still runs from its own end to its other, through both
    polys = [box(0, 0, 5, 4), box(5, 0, 10, 10), box(0, 6, 5, 10)]
    chains = [{"pts": [[5, 10], [5, 0]], "left": 0, "right": 1, "mesh": True}]
    got = follow_paths(polys, chains, lambda p: np.asarray(p, float), lambda p: p, owner=[0, 1, 0])
    assert got[0] == [[5.0, 10.0], [5.0, 6.0], [5.0, 4.0], [5.0, 0.0]]


def test_a_facet_the_line_decided_is_one_colour_even_where_the_texture_folds():
    from tex2ldraw.pipeline import follow_cells
    # the right facet's texture reaches over the left one's (a fold): x 4..10
    cells = [box(0, 0, 5, 10), box(4, 0, 10, 10)]
    polys, chains = halves(4.6)
    chains[0]["mesh"] = True
    decided = {}
    follow_mesh(polys, np.array([1, 2]), chains, cells, lambda p: p, decided=decided)
    assert decided == {0: 1, 1: 2}
    faces = [(1, None, 0), (2, None, 0), (2, None, 1), (1, None, 1), (5, None)]
    assert [f[0] for f in follow_cells(faces, decided)] == [1, 1, 2, 2, 5]


def test_a_facet_the_line_decided_is_one_face_and_so_is_a_one_coloured_one_beside_it():
    from tex2ldraw.mesh import MeshParams
    from tex2ldraw.pipeline import follow_cells
    tri = lambda *p: np.array(p, float)
    cells = [Polygon([(0, 0), (10, 0), (0, 10)]), Polygon([(10, 0), (10, 10), (0, 10)]), Polygon([(10, 0), (20, 0), (10, 10)])]
    faces = [(1, tri((0, 0), (10, 0), (0, 5)), 0), (2, tri((10, 0), (0, 10), (0, 5)), 0),   # decided: cut, two colours
             (2, tri((10, 0), (10, 10), (5, 5)), 1), (2, tri((10, 10), (0, 10), (5, 5)), 1),  # beside: one colour, cut
             (1, tri((10, 0), (20, 0), (15, 5)), 2), (3, tri((10, 0), (15, 5), (10, 10)), 2)]  # beside: two colours, left
    out = follow_cells(faces, {0: 1}, {1, 2}, cells, MeshParams(), None)
    by = {}
    for f in out:
        by.setdefault(f[2], []).append(f)
    assert [f[0] for f in by[0]] == [1] and Polygon(by[0][0][1]).equals(cells[0])
    assert [f[0] for f in by[1]] == [2] and Polygon(by[1][0][1]).equals(cells[1])
    assert sorted(f[0] for f in by[2]) == [1, 3]


def test_the_line_is_the_meshs_own_edges_corner_to_corner_ends_and_all():
    from tex2ldraw.pipeline import follow_paths
    cells = [Polygon([(0, 0), (5, 0), (5, 5), (6, 5), (6, 10), (0, 10)]),
             Polygon([(5, 0), (10, 0), (10, 10), (6, 10), (6, 5), (5, 5)])]
    polys, chains = halves(5.4)
    chains[0]["mesh"] = True
    f = lambda p: np.asarray(p, float)
    sides = {}
    out, _ = follow_mesh(polys, np.array([1, 2]), chains, cells, f, sides=sides)
    assert set(sides[0].values()) <= {0, 1} and sides[0]
    got = follow_paths(out, chains, f, lambda p: p, None, cells, sides)
    assert got[0] == [[6.0, 10.0], [6.0, 5.0], [5.0, 5.0], [5.0, 0.0]]


def test_a_corner_in_the_middle_of_a_neighbours_edge_laid_a_little_off_it_still_joins_the_border():
    from tex2ldraw.pipeline import follow_paths
    # the left facet's long edge x = 5; the two right facets meet in its middle, 0.3 px off it
    cells = [box(0, 0, 5, 10), Polygon([(5, 0), (10, 0), (10, 5), (5.3, 5)]), Polygon([(5.3, 5), (10, 5), (10, 10), (5, 10)])]
    polys, chains = halves(4.6)
    chains[0]["mesh"] = True
    f = lambda p: np.asarray(p, float)
    sides = {}
    out, _ = follow_mesh(polys, np.array([1, 2]), chains, cells, f, sides=sides)
    got = follow_paths(out, chains, f, lambda p: p, None, cells, sides)
    assert got[0] == [[5.0, 10.0], [5.3, 5.0], [5.0, 0.0]]


def test_a_whole_facet_leaves_out_corners_on_a_straight_edge_of_it_on_the_part():
    from tex2ldraw.mesh import MeshParams
    from tex2ldraw.pipeline import follow_cells
    # a triangle of the part whose ring kept a corner in the middle of an edge, laid a little off it
    cells = [Polygon([(0, 0), (5, 0.3), (10, 0), (5, 8)])]
    on_part = {(0.0, 0.0): (0, 0, 0), (5.0, 0.3): (5, 0, 0), (10.0, 0.0): (10, 0, 0), (5.0, 8.0): (5, 0, 8)}
    xyz = lambda ci, pts: np.array([on_part[(float(p[0]), float(p[1]))] for p in pts], float)
    faces = [(1, np.array([(0, 0), (5, 0.3), (5, 8)], float), 0), (2, np.array([(5, 0.3), (10, 0), (5, 8)], float), 0)]
    out = follow_cells(faces, {0: 2}, (), cells, MeshParams(), None, xyz)
    assert len(out) == 1 and out[0][0] == 2
    assert sorted(map(tuple, np.round(out[0][1], 3).tolist())) == [(0.0, 0.0), (5.0, 8.0), (10.0, 0.0)]


def test_where_the_colours_stop_meeting_the_line_goes_on_along_the_mesh_to_the_corner_by_its_end():
    from shapely.strtree import STRtree
    from tex2ldraw.pipeline import _mesh_border
    # a 3 x 2 grid of square facets; areas 0 | 1 meet along x = 10 only up to y = 10, a third above
    cells = [box(x, y, x + 10, y + 10) for y in (0, 10) for x in (0, 10, 20)]
    side = {0: 0, 1: 1}          # the bottom row's first two: the line crossed them
    pa, pb = box(0, 0, 10, 10), box(10, 0, 30, 10)
    got = _mesh_border(cells, STRtree(cells), side, 0, 1, pa, pb, np.array([[10.5, -0.5], [9.0, 19.0]]))
    assert got.tolist() == [[10.0, 0.0], [10.0, 10.0], [10.0, 20.0]]


def test_a_triangle_of_the_part_in_two_cells_goes_whole_to_one_area():
    # the part's triangle x 4..10 has its texture in two cells (4..6 and 6..10); the line at 5.4
    # runs through the first only. Cell by cell that one would go right (0.6 of 2 is left's), and
    # so does the triangle here; with the line at 6.5 the first cell alone would go left, the
    # triangle (2.5 of 6) still goes right, all of it: the part has no edge at 6
    cells = [box(0, 0, 4, 10), box(4, 0, 6, 10), box(6, 0, 10, 10)]
    polys, chains = halves(6.5)
    chains[0]["mesh"] = True
    decided = {}
    out, _ = follow_mesh(polys, np.array([1, 2]), chains, cells, lambda p: p, decided=decided, groups=[0, 1, 1])
    assert out[0].equals(box(0, 0, 4, 10)) and out[1].equals(box(4, 0, 10, 10))
    assert decided == {1: 2, 2: 2}
    alone, _ = follow_mesh(*halves(6.5)[:1], np.array([1, 2]), chains, cells, lambda p: p)
    assert alone[0].equals(box(0, 0, 6, 10))  # without the triangles: the crossed cell's own edge


def test_whole_parents_joins_a_triangles_cells_where_they_lie_together():
    from tex2ldraw.surfaces import Cell, whole_parents
    A = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 0]])
    B = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0.2, 0]])  # another map, agreeing with A along y = 0
    sq = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    cells = [Cell(sq(0, 0, 4, 4), A, parent=0), Cell(sq(0, -4, 4, 0), B, parent=0),   # one triangle, two maps
             Cell(sq(20, 0, 24, 4), A, parent=0),                                      # its texture elsewhere too
             Cell(sq(4, 0, 8, 4), A, parent=1), Cell(sq(8, 0, 12, 4), A, parent=1)]    # not asked for
    out = whole_parents(cells, {0})
    assert len(out) == 4
    joined = out[0]
    assert Polygon(joined.poly).equals(box(0, -4, 4, 4)) and joined.parent == 0 and len(joined.pieces) == 2
    for c in cells[:2]:  # every point where it was
        inside = c.poly * 0.8 + c.poly.mean(0) * 0.2
        assert np.allclose(joined.points(inside), c.points(inside))
    assert out[1] is cells[2] and out[2] is cells[3] and out[3] is cells[4]
    assert whole_parents(cells, {5}) is cells


def test_a_point_on_a_cells_straight_edge_is_no_point_of_the_line():
    # the lower facet's outline has a corner at (4, 5) that is no corner of the part (its edge
    # runs straight through it): the line gets the part's corners only
    from tex2ldraw.pipeline import follow_paths
    cells = [box(0, 5, 10, 10), Polygon([(0, 0), (10, 0), (10, 5), (4, 5), (0, 5)])]
    polys = [box(0, 5.3, 10, 10), box(0, 0, 10, 5.3)]
    chains = [{"pts": [[0, 5.3], [10, 5.3]], "left": 0, "right": 1, "mesh": True}]
    owner, sides = [], {}
    out, _ = follow_mesh(polys, np.array([1, 2]), chains, cells, lambda p: p, owner, sides=sides)
    flat = lambda ci, pts: np.c_[np.asarray(pts, float), np.zeros(len(pts))]
    with_corner = follow_paths(out, chains, lambda p: np.asarray(p, float), lambda p: p, owner, cells, sides)
    assert with_corner[0] == [[0, 5], [4, 5], [10, 5]]
    got = follow_paths(out, chains, lambda p: np.asarray(p, float), lambda p: p, owner, cells, sides, flat)
    assert got[0] == [[0, 5], [10, 5]]


def test_a_stretch_of_a_line_gets_only_the_border_alongside_it():
    # the line between the two areas in three lines end to end, the middle one following the mesh:
    # its points are the border between its own ends, not the whole border of the two areas
    from tex2ldraw.pipeline import follow_paths
    cells = [box(x, y, x + 5, y + 5) for y in (0, 5) for x in (0, 5, 10, 15)]
    polys = [box(0, 5.3, 20, 10), box(0, 0, 20, 5.3)]
    side = {"left": 0, "right": 1}
    chains = [{"pts": [[0, 5.3], [5, 5.3]], **side},
              {"pts": [[5, 5.3], [15, 5.3]], **side, "mesh": True},
              {"pts": [[15, 5.3], [20, 5.3]], **side}]
    owner = []
    out, _ = follow_mesh(polys, np.array([1, 2]), chains, cells, lambda p: p, owner)
    got = follow_paths(out, chains, lambda p: np.asarray(p, float), lambda p: p, owner)  # the older way
    assert list(got) == [1]
    xs = [p[0] for p in got[1]]
    assert min(xs) >= 5 - 1e-6 and max(xs) <= 15 + 1e-6
    sides = {}
    out, _ = follow_mesh(polys, np.array([1, 2]), chains, cells, lambda p: p, owner, sides=sides)
    got = follow_paths(out, chains, lambda p: np.asarray(p, float), lambda p: p, owner, cells, sides)
    assert got[1] == [[5, 5], [10, 5], [15, 5]]


def _bent(deg):
    """A 20 x 10 print on two 10 x 10 facets meeting at x = 10, the right one turned up by deg."""
    from tex2ldraw.surfaces import Cell, Surface
    a = np.radians(deg)
    left = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 0]])
    right = np.array([[np.cos(a), 0, 10 - 10 * np.cos(a)], [0, 1.0, 0], [np.sin(a), 0, -10 * np.sin(a)]])
    cells = [Cell(np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float), left),
             Cell(np.array([[10, 0], [20, 0], [20, 10], [10, 10]], float), right)]
    return Surface("bent", cells, (20, 10))


def test_a_line_along_a_crease_is_found_and_one_across_it_or_off_it_is_not():
    from tex2ldraw.pipeline import crease_runs
    chains = [{"pts": [[10.4, 0], [10.2, 3], [9.8, 6], [10.1, 10]], "left": 0, "right": 1},   # along the crease
              {"pts": [[2, 5], [8, 5], [14, 5], [19, 5]], "left": 0, "right": 1},              # across it
              {"pts": [[4, 0], [4, 5], [4, 10]], "left": 0, "right": 1},                       # on the flat facet
              {"pts": [[10, 0], [10, 10]], "left": -1, "right": 1}]                            # the print's rim
    runs = crease_runs(_bent(60), chains, lambda p: np.asarray(p, float), angle=40)
    assert runs == {0: [[0, 3]]}
    # a gentler bend than the angle asked for is no crease
    assert crease_runs(_bent(20), chains, lambda p: np.asarray(p, float), angle=40) == {}
