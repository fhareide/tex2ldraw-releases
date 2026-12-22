"""Print cut off at a part's subfiles without patternable surfaces: finding their polygons and
writing the subfiles again with the ones a print reaches moved (releases issue #60)."""
from types import SimpleNamespace

import numpy as np

from tex2ldraw import partcut, patternable

FILES = {
    "x.dat": "0 Head\r\n0 Name: x.dat\r\n0 BFC CERTIFY CCW\r\n\r\n"
             "1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\xs01.dat\r\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\xs02.dat\r\n"
             "1 16 0 0 0 -1 0 0 0 1 0 0 0 1 s\\xs01.dat\r\n1 16 0 0 0 -1 0 0 0 1 0 0 0 1 s\\xs02.dat\r\n",
    "s\\xs01.dat": "0 ~Head Face Half without Patternable Area\r\n0 Name: s\\xs01.dat\r\n0 Author: A [a]\r\n"
                   "0 BFC CERTIFY CCW\r\n\r\n"
                   "4 16 1 0 0 2 0 0 2 1 0 1 1 0\r\n"      # beside the patternable quad: shares the edge x = 1
                   "3 16 5 0 0 6 0 0 6 1 0\r\n"            # far from it
                   "5 24 1 0 0 1 1 0 0 0 0 2 0 0\r\n",
    "s\\xs02.dat": "0 ~Head Mouth Half Patternable Area\r\n0 Name: s\\xs02.dat\r\n0 Author: A [a]\r\n"
                   "0 BFC CERTIFY CW\r\n0 !HISTORY 2024-01-01 [a] Made\r\n\r\n"
                   "4 16 0 0 0 0 1 0 1 1 0 1 0 0\r\n",
}


def library(monkeypatch):
    find = lambda name, *a, **k: next((n for n in FILES if n.lower() == name.lower()), None)
    for mod in (patternable, partcut):
        monkeypatch.setattr(mod, "find_file", find)
        monkeypatch.setattr(mod, "read_text", lambda path: FILES[path])
    partcut.unpatternable.cache_clear()


def test_the_polygons_of_the_subfiles_without_patternable_area(monkeypatch):
    library(monkeypatch)
    ps = patternable.polygons("x")
    assert len(ps) == 4 and {p["sub"] for p in ps} == {"s\\xs01.dat"} and all(p["direct"] for p in ps)
    assert sorted({p["line"] for p in ps}) == [5, 6] and len({p["ref"] for p in ps}) == 2
    quads = [p["poly"] for p in ps if len(p["poly"]) == 4]
    assert sorted(float(q[:, 0].mean()) for q in quads) == [-1.5, 1.5]  # once as written, once mirrored
    for q in quads:  # wound counter-clockwise seen from outside in the part's frame, mirrored or not
        assert np.cross(q[1] - q[0], q[2] - q[0])[2] > 0


def test_faces_a_print_reaches_move_to_the_patternable_subfile_beside_them(monkeypatch):
    library(monkeypatch)
    spec = SimpleNamespace(part="x", faces=(("Paint", "Shell"),))
    polys = patternable.polygons("x")
    held = {"area": 2.0, "polys": [{**p, "area": 0.5} for p in polys], "files": []}
    monkeypatch.setattr(patternable, "held_back", lambda spec, image: held)
    a = patternable.adapted(spec, "print.png", "Some One [someone]")
    assert [(m["sub"], m["to"], m["line"], m["area"]) for m in a["moved"]] == [("s\\xs01.dat", "s\\xs02.dat", 5, 1.0)]
    assert [(x["line"], x["why"]) for x in a["left"]] == [(6, "no patternable subfile beside it touches it")]
    one, two = a["files"]["s\\xs01.dat"].split("\r\n"), a["files"]["s\\xs02.dat"].split("\r\n")
    assert "4 16 1 0 0 2 0 0 2 1 0 1 1 0" not in one and "3 16 5 0 0 6 0 0 6 1 0" in one
    assert "5 24 1 0 0 1 1 0 0 0 0 2 0 0" in one  # lines other than faces stay
    assert two[-2] == "4 16 1 1 0 2 1 0 2 0 0 1 0 0"  # turned round: that file winds clockwise
    history = [l for l in one + two if "!HISTORY" in l and "[someone]" in l]
    assert len(history) == 2 and two.index(history[1]) == two.index("0 !HISTORY 2024-01-01 [a] Made") + 1
    assert one.index(history[0]) == one.index("0 BFC CERTIFY CCW") + 2  # a header with no history: after it
    assert a["files"]["s\\xs01.dat"].endswith("\r\n")
    assert patternable.adapted(spec, "print.png", "")["files"]["s\\xs02.dat"].count("!HISTORY") == 1  # no author: none added


def test_nothing_held_back_writes_nothing(monkeypatch):
    monkeypatch.setattr(patternable, "held_back", lambda spec, image: {"area": 0.0, "polys": [], "files": []})
    assert patternable.adapted(SimpleNamespace(part="x", faces=()), "print.png") is None
