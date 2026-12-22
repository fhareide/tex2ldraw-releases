import numpy as np

from tex2ldraw import mesh_tools


def _grid(n=8, size=10.0, z=lambda x, y: 0.0):
    tris, xs = [], np.linspace(0, size, n + 1)
    for i in range(n):
        for j in range(n):
            a, b, c, d = [(xs[p], xs[q], z(xs[p], xs[q])) for p, q in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
            tris += [(a, b, c), (a, c, d)]
    return np.array(tris)


def test_weld_merges_close_corners_and_drops_flattened_triangles():
    tris = np.array([[(0, 0, 0), (10, 0, 0), (0, 10, 0)], [(10.0005, 0, 0), (10, 10, 0), (0, 10, 0)],
                     [(0, 0, 0), (0.0004, 0, 0), (0, 0.0003, 5)]])
    V, F, R = mesh_tools.from_tris(tris, weld=0.001)
    assert len(V) == 4 and len(F) == 2  # the third one is flat now, and its far corner unused
    V, F, R = mesh_tools.weld_mesh(V, F, R, 20)
    assert len(F) == 0


def test_simplify_flattens_a_flat_grid_and_keeps_its_outline():
    V, F, R = mesh_tools.from_tris(_grid())
    V2, F2, R2 = mesh_tools.simplify(V, F, R, 0.01)
    assert len(F2) <= 8 < len(F)
    # the square's corners stay, and the area is the same
    area = lambda V, F: sum(np.linalg.norm(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])) / 2 for f in F)
    assert abs(area(V2, F2) - 100) < 1e-6
    for c in [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]:
        assert np.min(np.linalg.norm(V2 - c, axis=1)) < 1e-9


def test_simplify_stays_within_the_error_and_holds_region_borders():
    bump = lambda x, y: 0.3 * np.sin(x / 3) * np.cos(y / 3)
    tris = _grid(16, 20.0, bump)
    region = np.array([int(t[:, 0].mean() > 10) for t in tris])  # two colour regions, border at x = 10
    V, F, R = mesh_tools.from_tris(tris, region)
    V2, F2, R2 = mesh_tools.simplify(V, F, R, 0.05)
    assert len(F2) < len(F)
    # every corner left is on the surface within the error
    assert np.max(np.abs(V2[:, 2] - bump(V2[:, 0], V2[:, 1]))) < 0.05
    # the border between the regions stays at x = 10
    border = {v for i, f in enumerate(F2) for v in f if R2[i] == 0} & {v for i, f in enumerate(F2) for v in f if R2[i] == 1}
    assert border and all(abs(V2[v, 0] - 10) < 1e-6 for v in border)
    # keep: no fewer triangles than asked
    assert len(mesh_tools.simplify(V, F, R, 1.0, keep=0.5)[1]) >= len(F) // 2


def test_plain_part_writes_a_subpart_per_region_with_its_edge_lines(monkeypatch):
    # Releases issue #43: a part LDraw lacks, plain from its mesh: a cube of two colour regions
    # (top and the rest), its 12 edges as type 2 lines in the subparts of their faces.
    from tex2ldraw import plain_part
    from tex2ldraw.ldraw_out import mesh_check
    s = 10.0
    c = np.array([(x, y, z) for x in (0, s) for y in (0, s) for z in (0, s)])
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    tris = np.array([c[[q[0], q[k], q[k + 1]]] for q in quads for k in (1, 2)])[:, ::-1]  # LEGO's winding
    region = np.array([1 if np.allclose(t[:, 1], 0) else 0 for t in tris])
    monkeypatch.setattr(plain_part, "mesh", lambda stem: (tris, region, ["Shell", "Exp_ColorChange_1"]))
    b = plain_part.build("cube", plain_part.Settings(), name="cube.dat", title="Cube")
    assert [n for n, _ in b.subfiles] == ["s\\cubes01.dat", "s\\cubes02.dat"]
    assert b.text.count("1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\cube") == 2
    lines = [l for _, t in b.subfiles for l in t.splitlines()]
    assert sum(l.startswith("2 ") for l in lines) == 12 and not any(l.startswith("5 ") for l in lines)
    assert sum(l.startswith("4 ") for l in lines) == 6  # flat pairs joined into quads
    assert b.stats["open_edges"] == 0 and b.stats["regions"] == 2
    # one file when asked
    one = plain_part.build("cube", plain_part.Settings(subparts=False), name="cube.dat")
    assert not one.subfiles and sum(l.startswith("2 ") for l in one.text.splitlines()) == 12
    # each face as the parts with a print write LEGO's triangles (lego_parts._plain, then part_text)
    from tex2ldraw.ldraw_out import ccw_line
    from tex2ldraw.lego_parts import _plain
    raw = plain_part.build("cube", plain_part.Settings(subparts=False, quads=False), name="cube.dat")
    mine = {l for l in raw.text.splitlines() if l.startswith("3 ")}
    theirs = {ccw_line(_plain(t)) for t in tris}
    norm = lambda l: tuple(round(float(x), 3) for x in l.split()[2:])
    assert {norm(l) for l in mine} == {norm(l) for l in theirs}
    assert mesh_check(one.text.splitlines())["over_edges"] == 0


def _cube(s=10.0):
    c = np.array([(x, y, z) for x in (0, s) for y in (0, s) for z in (0, s)], float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return np.array([c[[q[0], q[k], q[k + 1]]] for q in quads for k in (1, 2)])


def test_edits_by_hand_find_their_corners_by_place():
    V, F, R = mesh_tools.from_tris(_cube())
    # move: a corner pulled out; it is still the same 12 triangles
    V2, F2, R2, missed = mesh_tools.apply_edits(V, F, R, [{"op": "move", "at": [10, 10, 10], "to": [12, 12, 12]}])
    assert missed == 0 and len(F2) == 12 and np.min(np.linalg.norm(V2 - 12, axis=1)) < 1e-9
    # merge: a corner onto its neighbour, the two triangles between them gone
    V2, F2, R2, missed = mesh_tools.apply_edits(V, F, R, [{"op": "merge", "at": [10, 10, 10], "to": [0, 10, 10]}])
    assert missed == 0 and len(V2) == 7 and len(F2) < 12
    # delete one triangle; an edit whose corner is not there is counted, not made
    V2, F2, R2, missed = mesh_tools.apply_edits(V, F, R, [{"op": "delete", "tri": V[F[0]].tolist()},
                                                          {"op": "move", "at": [5, 5, 5], "to": [0, 0, 0]}])
    assert len(F2) == 11 and missed == 1
    # flip: the side's quad split along its other diagonal
    f = F[0]
    a, b = V[f[0]], V[f[2]]
    shared = [k for k in range(len(F)) if f[0] in F[k] and f[2] in F[k]]
    assert len(shared) == 2
    V2, F2, R2, missed = mesh_tools.apply_edits(V, F, R, [{"op": "flip", "a": a.tolist(), "b": b.tolist()}])
    assert missed == 0
    i, j = mesh_tools._near(V2, a), mesh_tools._near(V2, b)
    assert not any(i in g and j in g for g in F2.tolist())
    # still closed, every edge on two triangles wound opposite ways
    from collections import Counter
    e = Counter((int(g[k]), int(g[(k + 1) % 3])) for g in F2 for k in range(3))
    assert all(e[(q, p)] == 1 for (p, q) in e)


def test_edge_line_edits(monkeypatch):
    from tex2ldraw import plain_part
    tris = _cube()[:, ::-1]
    monkeypatch.setattr(plain_part, "mesh", lambda stem: (tris, np.zeros(len(tris), int), ["Shell"]))
    s = plain_part.Settings(subparts=False)
    lines = lambda b, k: [l for l in b.text.splitlines() if l.startswith(k)]
    # an edge line taken off one of the cube's edges, and one put on a side's diagonal (no quads)
    off = plain_part.build("cube", s, edits=[{"op": "edge", "a": [0, 0, 0], "b": [10, 0, 0], "line": "none"}])
    assert len(lines(off, "2 ")) == 11 and off.stats["edits_missed"] == 0
    flat = plain_part.Settings(subparts=False, quads=False)
    on = plain_part.build("cube", flat, edits=[{"op": "edge", "a": [0, 0, 0], "b": [0, 10, 10], "line": "edge"}])
    assert len(lines(on, "2 ")) == 13 and on.stats["edits_missed"] == 0
    miss = plain_part.build("cube", s, edits=[{"op": "edge", "a": [3, 3, 3], "b": [10, 0, 0], "line": "edge"}])
    assert miss.stats["edits_missed"] == 1
