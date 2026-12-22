"""Builder app import, offline: studs from connectivity, OBJ layout."""
import numpy as np
import pytest

from tex2ldraw import builder_app, geomdump, lego, lego_model
from tex2ldraw.builder_app import Brick, Mesh

PLAIN = lego_model.Element("6100322", "3004", "M", "", "", [lego_model.PartRef("3004", "M", "212")], 2)
TORSO = lego_model.Element("6430040", "76382", "AJ", "1024697", "J", [
    lego_model.PartRef("3814", "T", "102", [("1024697_0_VME_11003814_2DP_Back_2", "J", "VME_11003814_2DP_Back_2"),
                                            ("1024697_0_VME_11003814_2DP_Front_1", "J", "VME_11003814_2DP_Front_1")]),
    lego_model.PartRef("3818", "L", "102")])

# 3001's top field: a 2 x 4 brick has its 8 studs at the odd/odd nodes of a 9 x 5 grid
XML_3001 = """<LEGOPrimitive><Connectivity>
<Custom2DField type="23" width="8" height="4" transformation="1,0,0,0,1,0,0,0,1,-0.4,0.96,-1.2">
18:1:1,23:4:1,18:2:1,23:4:1,18:2:1,23:4:1,18:2:1,23:4:1,18:1:1,
23:4:1,0:4:1,23:4:1,0:4:1,23:4:1,0:4:1,23:4:1,0:4:1,23:4:1,
18:2:1,23:4:1,18:4:1,23:4:1,18:4:1,23:4:1,18:4:1,23:4:1,18:2:1,
23:4:1,0:4:1,23:4:1,0:4:1,23:4:1,0:4:1,23:4:1,0:4:1,23:4:1,
18:1:1,23:4:1,18:2:1,23:4:1,18:2:1,23:4:1,18:2:1,23:4:1,18:1:1
</Custom2DField>
<Custom2DField type="22" width="8" height="4" transformation="1,0,0,0,1,0,0,0,1,-0.4,0,-1.2">
22:1:1,22:2:1,22:2:1,22:2:1,22:2:1,22:2:1,22:2:1,22:2:1,22:1:1,
22:2:1,15:4:1,23:4:1,15:4:1,23:4:1,15:4:1,23:4:1,15:4:1,22:2:1,
22:2:1,23:4:1,7:4:2,23:4:1,7:4:2,23:4:1,7:4:2,23:4:1,22:2:1,
22:2:1,15:4:1,23:4:1,15:4:1,23:4:1,15:4:1,23:4:1,15:4:1,22:2:1,
22:1:1,22:2:1,22:2:1,22:2:1,22:2:1,22:2:1,22:2:1,22:2:1,22:1:1
</Custom2DField></Connectivity>
<Decoration faces="VME_11003001_2DP_Back_1,VME_11003001_2DP_Front_1"/></LEGOPrimitive>"""


def test_studs_from_connectivity():
    studs = builder_app.stud_positions(XML_3001)
    assert len(studs) == 8  # only the top (type 23) field, not the tubes underneath
    xs = sorted({round(c[0], 3) for c, _ in studs})
    zs = sorted({round(c[2], 3) for c, _ in studs})
    assert xs == [0.0, 0.8, 1.6, 2.4] and zs == [-0.8, 0.0]
    assert all(abs(c[1] - 0.96) < 1e-9 and np.allclose(up, [0, 1, 0]) for c, up in studs)


def test_stud_mesh_faces_outward_and_skips_modelled_studs():
    m = builder_app.stud_mesh(XML_3001)
    assert len(m.f) == 8 * 3 * builder_app.STUD_SEGS
    t = m.v[m.f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    cen = t.mean(1)
    # every face points away from its own stud's axis or up
    studs = np.array([c for c, _ in builder_app.stud_positions(XML_3001)])
    near = studs[np.argmin(np.linalg.norm(cen[:, None, [0, 2]] - studs[None, :, [0, 2]], axis=2), axis=1)]
    out = cen - near
    out[:, 1] = np.where(np.abs(n[:, 1]) > 1e-9, 1.0, 0.0)
    assert np.all(np.einsum("ij,ij->i", n, out) > 0)
    # a shell that already has a stud there (e.g. the minifig head) keeps its own
    shell = np.array([[0.0, 0.96 + builder_app.STUD_H, 0.0]])
    assert len(builder_app.stud_mesh(XML_3001, shell).f) == 7 * 3 * builder_app.STUD_SEGS


def test_obj_text_reads_back_like_a_geomdump(tmp_path):
    quad = Mesh("VME_11003001_2DP_Front_1", np.array([[-0.4, 0, 0.402], [2.8, 0, 0.402], [2.8, 0.96, 0.402], [-0.4, 0.96, 0.402]]),
                np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), np.array([[0, 1, 2], [0, 2, 3]]))
    shell = Mesh("Shell", quad.v.copy(), quad.vt.copy(), quad.f.copy())
    brick = Brick("3001", "S", [shell, quad], XML_3001, {})
    path = tmp_path / "OBJ" / "3001.obj"
    path.parent.mkdir()
    path.write_text(builder_app.obj_text(brick))
    objs = geomdump.load_obj(str(path))
    assert set(objs) == {"Shell", "VME_11003001_2DP_Front_1", "Studs"}
    front = objs["VME_11003001_2DP_Front_1"]
    # metres in the file, LDraw units (x2500, Y and Z flipped) once loaded
    assert np.allclose(front.tris.reshape(-1, 3).min(0), [-10, -24, -10.05])
    assert np.allclose(front.uvs[1], [[0, 0], [1, 1], [0, 1]])
    assert brick.decoration_surfaces == ["VME_11003001_2DP_Back_1", "VME_11003001_2DP_Front_1"]
    assert geomdump.obj_path("3001", str(tmp_path)) == str(path)


def test_element_names_from_the_catalog_and_safe_image_ids():
    el = TORSO
    cat = builder_app.Catalog({}, {"6430040": {"part": "973c32h32pr6401", "name": "Torso", "color": "Dark Orange"}})
    d = builder_app.element_dict(el, cat)
    assert (d["name"], d["color"], d["key"], d["decorated"]) == ("Torso", "Dark Orange", "6430040", True)
    with pytest.raises(ValueError):
        builder_app.image("element", "../../etc")


def test_part_name_falls_back_to_what_the_mould_variants_agree_on(monkeypatch):
    names = {"2431": "Tile 1 x 4 with Groove",
             "3626a": "Minifig Head [Plain] [Solid Stud]", "3626b": "Minifig Head [Plain] [Hollow Stud]",
             "3070a": "Tile 1 x 1 without Groove", "3070b": "Tile 1 x 1 with Groove",
             "3245a": "Brick 1 x 2 x 2 with Center Pin [Plain]", "3245b": "Brick 1 x 2 x 2 with Axle Holder",
             "30151a": "Brick Round 2 x 2 Dome Top, Blocked Open Stud",
             "30151b": "Brick Round 2 x 2 Dome Top, Hollow Stud",
             "44375a": "Dish 6 x 6 Inverted (Radar) with Hollow Studs"}
    monkeypatch.setattr(builder_app, "_part_names", lambda stamp: names)
    assert builder_app.part_name("2431") == "Tile 1 x 4 with Groove"  # the number itself wins
    assert builder_app.part_name("3626") == "Minifig Head"            # a qualifier in brackets goes
    assert builder_app.part_name("3070") == "Tile 1 x 1"              # so does a dangling "with"
    assert builder_app.part_name("3245") == "Brick 1 x 2 x 2"
    assert builder_app.part_name("30151") == "Brick Round 2 x 2 Dome Top"
    # one variant is kept whole: with nothing to compare it to, none of it is known to be the variant's
    assert builder_app.part_name("44375") == "Dish 6 x 6 Inverted (Radar) with Hollow Studs"
    assert builder_app.part_name("99999") == ""


@pytest.mark.lego
def test_texture_designs_from_fetched_set_models(tmp_path, monkeypatch):
    # newer prints are named after their own design: only the set model says which mould carries them
    monkeypatch.setattr(builder_app, "root", lambda: str(tmp_path))
    (tmp_path / "cache" / "models").mkdir(parents=True)
    (tmp_path / "cache" / "models" / "77985_VX1_A.lxfml").write_text(
        '<LXFML><Bricks><Brick designID="8165;A" itemNos="6629694" decorationBriefId="1083881;B">'
        '<Part uuid="u" designID="8165;A" partType="rigid" materials="1:0" '
        'decoration="1083881_0_VME_11220608_2DP_Top_1;B:VME_11220608_2DP_Top_1"/></Brick>'
        '<Brick designID="3005;L"><Part designID="3005;L" materials="1:0"/></Brick></Bricks></LXFML>')
    assert builder_app.texture_designs() == {"11220608": ["8165"]}


def test_set_list_that_ships_until_a_refresh(tmp_path, monkeypatch):
    import json, os
    monkeypatch.setattr(builder_app, "root", lambda: str(tmp_path))
    shipped = tmp_path / "builder_sets.json"
    shipped.write_text(json.dumps({"fetched": 100, "skus": ["10270"], "sets": {"10270": {"name": "Bookshop"}}}))
    monkeypatch.setattr(builder_app, "SETS_DATA", str(shipped))
    monkeypatch.setattr(builder_app, "_csv", lambda name, max_age=0: [] if name == "themes" else [
        {"set_num": "75575-1", "name": "Ilu Discovery", "year": "2023", "theme_id": "1"}])
    assert builder_app.skus() == ["10270"]  # nobody was asked
    monkeypatch.setattr(lego, "skulist", lambda: ["10270", "75575"])
    r = builder_app.refresh_sets()
    assert r["skus"] == ["10270", "75575"] and r["saved"] == [str(shipped), os.path.join(str(tmp_path), "cache", "builder_sets.json")]
    assert builder_app.catalog().sets["75575"]["name"] == "Ilu Discovery"


def test_packed_element_round_trips():
    for el in (PLAIN, TORSO):
        assert lego_model.unpack(lego_model.pack(el)) == el


def test_print_and_mould_numbers():
    assert builder_app.rb_base("3626cpr1234") == "3626c"
    assert builder_app.rb_base("973pat01") == "973"
    assert builder_app.mould_number("3626cpr1234") == "3626"
    assert builder_app.mould_number("3001") == "3001"
    assert builder_app.super_design("3626") == "11003626"
    assert builder_app.super_design("201324") == "11201324"


def test_index_lays_crawled_sets_over_the_shipped_one(tmp_path, monkeypatch):
    import gzip
    import json
    shipped = tmp_path / "builder_parts.json.gz"
    torso = TORSO
    with gzip.open(shipped, "wt", encoding="utf-8") as f:
        json.dump({"sets": {"111": {"bi": [], "elements": [lego_model.pack(torso)]},
                            "222": {"bi": [], "elements": []}}}, f)
    crawled = tmp_path / "index"
    crawled.mkdir()
    (crawled / "222.json").write_text(json.dumps({"bi": [], "elements": [lego_model.pack(torso)]}))
    monkeypatch.setattr(builder_app, "PARTS_DATA", str(shipped))
    monkeypatch.setattr(builder_app, "index_dir", lambda: str(crawled))
    assert builder_app.indexed_skus() == {"111", "222"}
    found = builder_app.mould_elements("3814")  # under its torso, not its assembly
    assert [ie.el.element for ie in found] == ["6430040"] and found[0].sets == {"111": 1, "222": 1}
    assert builder_app.mould_elements("76382") == []  # listed once
    assert builder_app.mould_elements("3818") == []  # nor again under its arm
    assert found[0].designs == ["76382", "3814", "3818"]
    plain = PLAIN
    assert builder_app.IndexedElement(plain, {}).moulds == ["3004"]


def test_print_description_reads_rebrickable_names_the_ldraw_way():
    d = builder_app.print_description
    assert d("Hips and Dark Tan Legs with Reddish brown Belt, Knee Wraps, Silver Belt Buckle, Tan Tunic, Keltic Knots Print",
             "Hips") == "Reddish Brown Belt, Knee Wraps, Silver Belt Buckle, Tan Tunic, Keltic Knots"
    assert d("Torso, Shirt with Pockets and Dark Green Collar Print, Tan Arms, Yellow Hands",
             "Torso [Plain]") == "Shirt with Pockets and Dark Green Collar"
    assert d("Minifig Head Grand Inquisitor, Red Eyes, Dark Bluish Gray Markings Print [Solid Stud]",
             "Minifig Head") == "Grand Inquisitor, Red Eyes, Dark Bluish Grey Markings"
    assert d("Tile 1 x 2 with White Fish (Koi) Print", "Tile 1 x 2") == "White Fish (Koi)"
    assert d("Minidoll Torso Girl with Sand Green Tunic, Light Aqua Arms, Light Nougat Hands") == "Sand Green Tunic"
    assert d("Minidoll Head, Medium Lavender Eyes, Pink Lips, Teeth") == "Medium Lavender Eyes, Pink Lips, Teeth"
    assert d("Brick 2 x 2") == ""
    assert d("Torso, Dual Molded Arms, Greek Tunic, Lines Print, White Sleeves", "Torso") == "Greek Tunic, Lines"
    assert d("Minifig Head Special, Kitten Face Print", "Minifig Head") == "Kitten Face"


def test_ldraw_dims_pads_sizes():
    assert builder_app.ldraw_dims("Tile 1 x 2") == "Tile  1 x  2"
    assert builder_app.ldraw_dims("Tile 1 x 1 Round") == "Tile  1 x  1 Round"
    assert builder_app.ldraw_dims("Slope Brick 31 1 x 2 x 0.667") == "Slope Brick 31  1 x  2 x  0.667"
    assert builder_app.ldraw_dims("Plate 10 x 10") == "Plate 10 x 10"
    assert builder_app.ldraw_dims("Minifig Torso") == "Minifig Torso"


def test_ldraw_pass_checks_each_part_once(tmp_path, monkeypatch):
    from tex2ldraw import rebrickable
    lib = tmp_path / "ldraw"
    (lib / "parts").mkdir(parents=True)
    monkeypatch.setattr(builder_app, "root", lambda: str(tmp_path / "out"))
    (tmp_path / "out" / "cache").mkdir(parents=True)
    monkeypatch.setattr(builder_app.config, "ldraw_dir", lambda: str(lib))
    monkeypatch.setattr(builder_app, "index_parts", lambda: {"973pr1", "3001"})
    asked = []
    monkeypatch.setattr(rebrickable, "library_part", lambda p, lib=None: asked.append(p) or ("3001" if p == "3001" else None))
    builder_app._ldraw.clear()
    assert builder_app.update_ldraw_parts(delay=0) == 2
    assert builder_app.ldraw_parts() == {"973pr1": "", "3001": "3001"}
    assert builder_app.update_ldraw_parts(delay=0) == 0 and sorted(asked) == ["3001", "973pr1"]  # nothing again
    builder_app._ldraw.clear()  # read back from its file
    assert builder_app.ldraw_parts() == {"973pr1": "", "3001": "3001"}
    builder_app._ldraw.clear()
