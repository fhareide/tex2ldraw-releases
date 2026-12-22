def test_quads_stay_on_one_facet_of_a_gently_turning_part():
    # releases #56: two facets of the part meet along x = 1, the second turned 0.05 degrees: flat within
    # the clean-up's tolerance, but two faces with a conditional line between them
    from tex2ldraw.ldraw_out import join_quads
    dy = 0.0008
    A = [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]
    B = [[1, 0, 0], [2, dy, 0], [2, dy, 1], [1, 0, 1]]
    across = ["3 4 0.5 0 0 1 0 0 1 0 1", f"3 4 1 0 0 1.5 {dy / 2} 0.5 1 0 1"]  # one on each facet, an edge shared
    assert len(join_quads([across])[0]) == 1                       # unaware of the part: one quad
    assert len(join_quads([across], facets=[A, B])[0]) == 2        # the quad would lie across the edge
    flat = [[1, 0, 0], [2, 0, 0], [2, 0, 1], [1, 0, 1]]            # the second facet in the first's plane
    level = ["3 4 0.5 0 0 1 0 0 1 0 1", "3 4 1 0 0 1.5 0 0.5 1 0 1"]
    assert len(join_quads([level], facets=[A, flat])[0]) == 1
    on_one = ["3 4 0 0 0 0.5 0 0 0.5 0 1", "3 4 0 0 0 0.5 0 1 0 0 1"]  # both on the first facet
    assert len(join_quads([on_one], facets=[A, B])[0]) == 1
