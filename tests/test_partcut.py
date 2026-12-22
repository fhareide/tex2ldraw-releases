"""partcut: a library part already split into its part without patternable surfaces."""
import os

from tex2ldraw.partcut import cut_part


def _lib(tmp_path):
    files = {
        "parts/9.dat": "0 Thing\n0 BFC CERTIFY CCW\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\9s00.dat\n"
                       "1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\9s01.dat\n",
        "parts/s/9s00.dat": "0 ~Thing without Patternable Areas\n0 BFC CERTIFY CCW\n"
                            "3 16 0 0 0 10 0 0 0 10 0\n",
        "parts/s/9s01.dat": "0 ~Thing Face\n0 BFC CERTIFY CCW\n3 16 0 0 5 10 0 5 0 10 5\n",
    }
    for name, text in files.items():
        p = tmp_path / name
        os.makedirs(p.parent, exist_ok=True)
        p.write_text(text)
    return str(tmp_path)


def test_part_without_patternable_surfaces_stays_a_reference(tmp_path):
    cut = cut_part("9.dat", lambda tri: "Front", _lib(tmp_path))  # the print would cover all of it
    assert "1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\9s00.dat" in cut.common
    assert not any("9s01.dat" in l for l in cut.common)  # the patternable one is cut and printed on
    assert len(cut.tris["Front"]) == 1 and abs(cut.tris["Front"][0][:, 2] - 5).max() < 1e-9
    assert cut.kept == ["s\\9s00.dat"] and len(cut.structure) == 1


def test_polygons_before_a_subfile(tmp_path):
    # releases #38: a polygon ahead of a subfile reference handed the subfile a list of faces
    # (TypeError: unhashable type: 'list'), so every fit to such a part failed
    root = _lib(tmp_path)
    (tmp_path / "parts/8.dat").write_text("0 Other\n0 BFC CERTIFY CCW\n3 16 0 0 9 10 0 9 0 10 9\n"
                                          "1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\9s01.dat\n")
    cut = cut_part("8.dat", lambda tri: "Front", root, faces=("Front",))
    assert len(cut.tris["Front"]) == 2
