"""Fitting LEGO's model of a part to an LDraw part that lies along another axis."""
import numpy as np

from tex2ldraw import geomdump as g


def _box(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([c[[q[i], q[j], q[k]]] for q in quads for i, j, k in ((0, 1, 2), (0, 2, 3))])


def _cut(tris, n=6):  # into finer triangles, as a real part's mesh is
    for _ in range(n // 2):
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tris = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return tris


def test_there_are_24_ways_to_stand_a_part_on_its_axes():
    turns = g.axis_turns()
    assert len(turns) == 24 and len({tuple(R.ravel()) for R in turns}) == 24
    assert all(np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1) for R in turns)


def test_a_part_lying_along_another_axis_is_stood_on_the_ldraw_part():
    """A beam with a foot at one end: LDraw has it along Z, LEGO along X (Technic beams, panels)."""
    ldraw = _cut(np.concatenate([_box((-9, -10, -70), (9, 10, 70)), _box((9, -10, 50), (29, 10, 70))]))
    target = g.FaceMesh(ldraw, np.zeros((len(ldraw), 3, 2)))
    ld = ldraw.reshape(-1, 3)
    want = next(R for R in g.axis_turns() if np.allclose(R, [[0, -1, 0], [0, 0, -1], [1, 0, 0]]))
    lego = (ldraw.reshape(-1, 3) @ want + [3.0, -2.0, 5.0]).reshape(-1, 3, 3)  # turned back and moved
    res, off, R, t = g._stood(lego.reshape(-1, 3), lego, target, ld)
    assert res < 0.05 and off < 0.01
    assert np.abs(lego.reshape(-1, 3) @ R.T + t - ld).max() < 0.05
    # no turn has the box of a part of another size: nothing to take
    assert g._stood(lego.reshape(-1, 3) * 2, lego * 2, target, ld) is None
