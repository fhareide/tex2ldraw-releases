"""A part LDraw lacks, split like the library's patterned multi-colour parts (69060, 51538p01)."""
import numpy as np
from PIL import Image

from tex2ldraw import parts_split
from tex2ldraw.geomdump import FaceMesh
from tex2ldraw.ldraw_out import PartHeader


def quad(x, u):
    """Two triangles at x, their UVs a square at u (an island of its own)."""
    t = np.array([[[x, 0, 0], [x + 1, 0, 0], [x + 1, 1, 0]], [[x, 0, 0], [x + 1, 1, 0], [x, 1, 0]]], float)
    uv = np.array([[[u, 0], [u + 0.2, 0], [u + 0.2, 0.2]], [[u, 0], [u + 0.2, 0.2], [u, 0.2]]], float)
    return t, uv


def test_islands_and_the_files(tmp_path):
    # the Shell has two islands, one printed; Exp_ColorChange_1 has one, not printed
    (a, ua), (b, ub), (c, uc) = quad(0, 0.0), quad(2, 0.5), quad(4, 0.75)
    objs = {"Shell": FaceMesh(np.concatenate([a, b]), np.concatenate([ua, ub])), "Exp_ColorChange_1": FaceMesh(c, uc)}
    assert parts_split.uv_islands(objs["Shell"].uvs).tolist() == [0, 0, 1, 1]
    img = np.zeros((100, 100, 4), np.uint8)
    img[85:95, 5:15, 3] = 255  # inside the first island (v up: the bottom rows)
    Image.fromarray(img).save(tmp_path / "p.png")
    regs = parts_split.regions(objs, ["Shell", "Exp_ColorChange_1"], [str(tmp_path / "p.png")])
    assert regs[0].patternable == {0} and regs[1].patternable == set()
    files = parts_split.build("999", "Thing", "999p01.dat", regs, [(0, 1, ["3 4 0 0 0 1 0 0 1 1 0"])],
                              {"Exp_ColorChange_1": 19}, PartHeader(title="Thing with Pattern", author="A"), ["5 24 0 0 0 1 0 0 0 1 0 1 1 0"])
    assert [n for n, _ in files.subfiles] == ["s\\999s01.dat", "s\\999s02.dat", "s\\999s03.dat"]
    assert [n for n, _ in files.pattern] == ["s\\999p01s02.dat"]  # replaces the patternable surfaces, same number
    assert files.refs[:3] == ["1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\999s01.dat",
                              "1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\999p01s02.dat",
                              "1 19 0 0 0 1 0 0 0 1 0 0 0 1 s\\999s03.dat"]  # the colour change on the reference
    clean = files.clean[1]
    assert "0 Name: 999.dat" in clean and "s\\999s02.dat" in clean and "p01" not in clean
    assert all(" 19 " not in l for _, t in files.subfiles for l in t.splitlines() if l.startswith("3 "))
    titles = [t.splitlines()[0] for _, t in files.subfiles]
    assert titles == ["0 ~Thing Main Colour without Patternable Surfaces", "0 ~Thing Main Colour Patternable Surfaces",
                      "0 ~Thing Colour Region 1 without Patternable Surfaces"]
