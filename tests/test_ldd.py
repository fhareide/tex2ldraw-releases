"""Prints from LDD's parts database: the .g reader, what the catalogue keeps, the OBJ it writes."""
import os
import struct

import numpy as np
import pytest
from PIL import Image

from tex2ldraw import autoparts, config, ldd
from tex2ldraw.batch import NAME_RE

# 3626's own top field: one stud at the only odd/odd node of a 3 x 3 grid. LDD's
# db writes the placement as an axis and an angle, with no transformation matrix.
XML_3626 = """<?xml version="1.0" encoding="UTF-8" standalone="no" ?>
<LEGOPrimitive versionMajor="1" versionMinor="0">
  <Annotations>
    <Annotation aliases="3626;30011;88475"/>
    <Annotation designname="ADMIRAL&apos;S HEAD"/>
  </Annotations>
  <Connectivity>
    <Custom2DField type="23" width="2" height="2" angle="0" ax="0" ay="1" az="0" tx="-0.4" ty="0.96" tz="-0.4">
      29:0,29:0,29:0,
      29:0,3:4:34,29:0,
      29:0,29:0,29:0
    </Custom2DField>
  </Connectivity>
</LEGOPrimitive>"""

# flat, and below the stud: a shell that reaches up over a stud has it already modelled
SHELL = [(0, 0, 0), (2, 0, 0), (2, 0, 2), (0, 0, 2)]
SHELL_F = [(0, 1, 2), (0, 2, 3)]
QUAD = [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
QUAD_F = [(0, 1, 2), (0, 2, 3)]
UVS = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.25), (0.0, 0.25)]


def pack(verts, tris, uvs=None, flags=None, trailing=b"edge data"):
    """A .g file as LDD writes one: header, positions, normals, optional UVs, indices, trailing data."""
    flags = (0x3b if uvs is not None else 0x3a) if flags is None else flags
    v = np.array(verts, "<f4")
    out = b"10GB" + struct.pack("<3I", len(v), 3 * len(tris), flags)
    out += v.tobytes() + np.zeros_like(v).tobytes()  # positions, then the normals nothing reads
    if uvs is not None:
        out += np.array(uvs, "<f4").tobytes()
    return out + np.array(tris, "<u4").tobytes() + trailing


@pytest.fixture
def known(monkeypatch):
    """Set what Rebrickable's parts dump names, without reaching for it."""
    from tex2ldraw import builder_app
    return lambda names: monkeypatch.setattr(builder_app, "_part_names", lambda stamp: names)


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A small parts database and an output folder, both in tmp_path.

    design 3626 has a shell, a printed surface 1, an unprinted surface 2 and three
    decorations: one good, one whose PNG is missing, one on a surface LDD does not ship.
    design 4444 is flexible, design 5555 has no shell of its own.
    """
    root = tmp_path / "db"
    lod = root / "Primitives" / "LOD0"
    lod.mkdir(parents=True)
    (root / "Decorations").mkdir()
    (lod / "3626.g").write_bytes(pack(SHELL, SHELL_F))
    (lod / "3626.g1").write_bytes(pack(QUAD, QUAD_F, UVS))
    (lod / "3626.g2").write_bytes(pack(QUAD, QUAD_F, UVS))
    (lod / "4444.g").write_bytes(pack(SHELL, SHELL_F, flags=0x3e))
    (root / "Primitives" / "3626.xml").write_text(XML_3626, encoding="utf-8")
    for deco in ("1001", "1002", "1003"):
        if deco != "1002":  # 1002 is mapped but has no texture
            Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(root / "Decorations" / f"{deco}.png")
    (root / "DecorationMapping.xml").write_text(
        '<?xml version="1.0"?><DecorationMapping>'
        '<Mapping decorationID="1001" designID="3626" surfaceID="1"/>'
        '<Mapping decorationID="1002" designID="3626" surfaceID="1"/>'
        '<Mapping decorationID="1003" designID="3626" surfaceID="7"/>'
        '<Mapping decorationID="1001" designID="4444" surfaceID="1"/>'
        '<Mapping decorationID="1001" designID="5555" surfaceID="1"/>'
        "</DecorationMapping>", encoding="utf-8")
    from tex2ldraw import builder_app
    monkeypatch.setattr(config, "config_path", lambda: str(tmp_path / "settings.json"))
    monkeypatch.setattr(config, "ldd_dir", lambda: str(root))
    monkeypatch.setattr(config, "ldd_out_dir", lambda: str(tmp_path / "out"))
    monkeypatch.setattr(config, "geomdump_dir", lambda: str(tmp_path / "dump"))
    monkeypatch.setattr(config, "builder_dir", lambda: str(tmp_path / "builder-app"))
    monkeypatch.setattr(builder_app, "_part_names", lambda stamp: {})  # no Rebrickable in the tests
    monkeypatch.setattr(builder_app, "_by_lego_design", lambda stamp: {})
    return root


@pytest.fixture
def catalogued(monkeypatch):
    """Set what Rebrickable's elements dump files under each LEGO design id."""
    from tex2ldraw import builder_app
    return lambda by_design: monkeypatch.setattr(builder_app, "_by_lego_design", lambda stamp: by_design)


@pytest.fixture
def library(tmp_path, monkeypatch):
    """Set the parts an LDraw library holds, as (name, title, Rebrickable keyword)."""
    lib = tmp_path / "ldraw"
    (lib / "parts").mkdir(parents=True)
    monkeypatch.setattr(config, "ldraw_dir", lambda: str(lib))

    def write(parts):
        from tex2ldraw import ldraw_lib
        for name, title, number in parts:
            # the blank lines are LDraw's own header style, and the keywords come after them
            (lib / "parts" / f"{name}.dat").write_text(
                f"0 {title}\n0 Name: {name}.dat\n\n0 BFC CERTIFY CCW\n\n"
                f"0 !KEYWORDS Minifigure, Rebrickable {number}, Set 1234\n\n4 16 0 0 0 1 0 0 1 0 1 0 0 1\n",
                encoding="utf-8")
        ldraw_lib._read_index.cache_clear()
        ldraw_lib._source_index.cache_clear()
        ldraw_lib._by_rebrickable.cache_clear()
        ldraw_lib._by_bricklink.cache_clear()
        return str(lib)
    return write


# -- the mesh reader --------------------------------------------------------
def test_read_g_reads_a_surface_and_flips_v(db):
    m = ldd.read_g(str(db / "Primitives" / "LOD0" / "3626.g1"), "Surface1")
    assert m.name == "Surface1"
    assert len(m.v) == 4 and len(m.f) == 2
    assert np.allclose(m.v, QUAD)
    # LDD stores V upside down: the OBJ wants 1 - v
    assert np.allclose(m.vt[:, 0], [u for u, _ in UVS])
    assert np.allclose(m.vt[:, 1], [1 - v for _, v in UVS])


def test_read_g_gives_a_shell_no_uvs(db):
    m = ldd.read_g(str(db / "Primitives" / "LOD0" / "3626.g"))
    assert len(m.v) == 4 and np.allclose(m.vt, 0)  # flags 0x3a: no texture coordinates to read


def test_read_g_skips_a_flexible_part(db):
    assert ldd.read_g(str(db / "Primitives" / "LOD0" / "4444.g")) is None


def test_read_g_rejects_another_format(tmp_path):
    (tmp_path / "x.g").write_bytes(b"OBJ!" + b"\0" * 32)
    with pytest.raises(ValueError):
        ldd.read_g(str(tmp_path / "x.g"))


# -- the catalogue ----------------------------------------------------------
def test_designs_keeps_only_prints_it_can_import(db):
    found = ldd.designs()
    assert list(found) == ["3626"]  # 4444 is flexible, 5555 has no shell
    d = found["3626"]
    assert (d.name, d.aliases, d.id) == ("ADMIRAL'S HEAD", ["30011", "88475"], "19003626")
    assert d.surfaces == [1, 2]  # both are written, printed or not
    assert d.decos == [("1001", 1)]  # 1002 has no PNG, 1003's surface 7 is not shipped


def test_designs_follows_the_mapping_file(db):
    assert ldd.designs()["3626"].decos == [("1001", 1)]
    Image.new("RGBA", (4, 4)).save(db / "Decorations" / "1002.png")
    (db / "DecorationMapping.xml").write_text(
        '<?xml version="1.0"?><DecorationMapping>'
        '<Mapping decorationID="1002" designID="3626" surfaceID="2"/>'
        "</DecorationMapping>", encoding="utf-8")
    assert ldd.designs()["3626"].decos == [("1002", 2)]


def test_no_database_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ldd_dir", lambda: str(tmp_path / "nothing"))
    assert not ldd.available() and ldd.designs() == {}


# -- importing --------------------------------------------------------------
def test_import_writes_an_obj_in_metres_with_named_surfaces(db):
    r = ldd.import_design("3626")
    text = open(ldd.obj_file("3626"), encoding="utf-8").read()
    assert [l.split(None, 1)[1] for l in text.splitlines() if l.startswith("o ")] == [
        "Shell", "VME_19003626_LDD_Surface1_1", "VME_19003626_LDD_Surface2_1", "Studs"]
    # LDD's centimetres become the GeomDump OBJs' metres
    xs = [float(l.split()[1]) for l in text.splitlines() if l.startswith("v ")]
    assert max(xs) == pytest.approx(0.02)
    assert r["design"] == "19003626" and not r["errors"]
    assert r["bricks"][0]["studs"] == 1  # the stud grid is read through the axis-angle placement


def test_the_shell_holds_the_printed_surfaces_too(db):
    """LDD's .g leaves out the area a printed surface covers, so the shell written here
    has to fold them back in: a viewer draws only the patch of the print it is showing,
    and without this a head is full of holes where its other prints go."""
    from tex2ldraw.geomdump import load_obj, obj_path
    ldd.import_design("3626")
    objs = load_obj(obj_path("ldd-3626"))
    shell = {tuple(np.round(p, 4)) for p in objs["Shell"].tris.reshape(-1, 3)}
    assert len(objs["Shell"].tris) == len(SHELL_F) + 2 * len(QUAD_F)
    for name, m in objs.items():
        if name.startswith("VME_"):
            assert {tuple(np.round(p, 4)) for p in m.tris.reshape(-1, 3)} <= shell, name


def test_an_obj_from_an_older_importer_is_offered_again(db):
    ldd.import_design("3626")
    d = ldd.designs()["3626"]
    assert ldd.have(d)
    obj = ldd.obj_file("3626")
    text = open(obj, encoding="utf-8").read()
    open(obj, "w", encoding="utf-8").write(text.replace(f" v{ldd.OBJ_VERSION} ", " "))
    assert not ldd.obj_current("3626") and not ldd.have(d)


def test_the_obj_does_not_depend_on_which_prints_are_picked(db):
    ldd.import_design("3626", ["1001"])
    one = open(ldd.obj_file("3626"), "rb").read()
    ldd.import_design("3626", [])
    assert open(ldd.obj_file("3626"), "rb").read() == one


def test_import_writes_textures_the_batch_reads(db):
    r = ldd.import_design("3626", ["1001"])
    assert r["textures"] == ["1001_0_VME_19003626_LDD_Surface1_1.png"]
    m = NAME_RE.match(r["textures"][0])
    assert m.groups() == ("1001", "0", "19003626", "Surface1")
    written = os.path.join(ldd.textures_dir(), r["textures"][0])
    assert open(written, "rb").read() == (db / "Decorations" / "1001.png").read_bytes()


def test_import_reports_a_print_it_cannot_write(db):
    r = ldd.import_design("3626", ["1002", "1001"])
    assert r["textures"] == ["1001_0_VME_19003626_LDD_Surface1_1.png"]
    assert len(r["errors"]) == 1 and "1002" in r["errors"][0]


def test_import_of_an_unknown_design(db):
    with pytest.raises(LookupError):
        ldd.import_design("9999")


def test_have_and_steps(db):
    d = ldd.designs()["3626"]
    assert not ldd.have(d)
    assert ldd.design_steps(d) == 2 and ldd.design_steps(d, []) == 1
    ldd.import_design("3626")
    assert ldd.have(d)


# -- how the rest of tex2ldraw finds it --------------------------------------
def test_design_ids_are_their_own(db):
    assert ldd.design_id("3626") == "19003626" and ldd.design_of("19003626") == "3626"
    assert ldd.design_of("11003626") is None  # the Builder app's number for the same mould
    assert ldd.design_of("custom-thing") is None


def test_obj_stem_and_aliases_come_from_the_import(db):
    ldd.import_design("3626", [])
    assert autoparts.obj_stems("19003626") == ["ldd-3626"]
    assert autoparts.obj_stem("19003626") == "ldd-3626"
    # read back from the copied XML, so a part keeps its other numbers without the db folder
    assert ldd.part_numbers("19003626") == ("30011", "88475")
    assert ldd.design_name("19003626") == "ADMIRAL'S HEAD"
    assert ldd.design_title("19003626") == "Admiral's Head"  # str.title would give "Admiral'S Head"


def test_rebrickable_names_the_mould_by_number_or_alias(db, monkeypatch, known):
    ldd.import_design("3626", [])
    d = ldd.designs()["3626"]
    known({"3626": "Minifig Head"})
    assert d.title == "Minifig Head"
    assert ldd.design_title("19003626") == "Minifig Head" == ldd.design_title("ldd-3626")
    known({"88475": "Minifig Head Plain"})  # only under one of the numbers it is also known by
    assert d.title == "Minifig Head Plain"
    # Rebrickable splits the mould into 3626a/b/c; what the variants agree on names the mould
    known({"3626a": "Minifig Head [Plain] [Solid Stud]", "3626b": "Minifig Head [Plain] [Hollow Stud]"})
    assert d.title == "Minifig Head"
    known({})  # offline, or a mould Rebrickable does not list: LDD's own name stands
    assert d.title == "Admiral's Head"
    assert ldd.design_name("19003626") == "ADMIRAL'S HEAD"  # the raw LDD name is still there


def test_an_ldd_mould_names_the_part_it_is_fitted_to(db, known, monkeypatch):
    from tex2ldraw.ui.server import App
    monkeypatch.setattr(autoparts, "ldraw_candidates", lambda *stems: [])
    ldd.import_design("3626")
    known({"30011": "Minifig Head"})
    faces = {"Surface1": "1001_0_VME_19003626_LDD_Surface1_1.png"}
    assert autoparts.ensure("19003626", faces).title == "Minifig Head"
    assert [r["title"] for r in App.api_original_search({"q": ["ldd-"]})] == ["Minifig Head"]
    # the title is no part of the fit, so a better name reaches a design already fitted
    autoparts.unregister("19003626")
    known({"30011": "Minifig Head Plain"})
    assert autoparts.ensure("19003626", faces).title == "Minifig Head Plain"


def test_a_decoration_id_says_which_printed_part_it_is(db, catalogued, library):
    """LDD numbers a print but never names it; Rebrickable files its elements under LEGO's
    design id, which for a printed part is that same number."""
    catalogued({"1001": ({"element": "6017976", "part": "3626cpr1083", "color": "Yellow",
                          "name": "Minifig Head with Blue Eyes and Grin Print"},)})
    library([("3626cpb1234", "Minifig Head with Blue Eyes and Grin Pattern", "3626cpr1083")])
    items = {i["deco"]: i for i in ldd.deco_dicts(ldd.designs()["3626"])}
    assert items["1001"]["name"] == "Minifig Head with Blue Eyes and Grin Print"
    assert items["1001"]["part"] == "3626cpr1083"
    assert items["1001"]["elements"] == [{"element": "6017976", "color": "Yellow"}]
    assert items["1001"]["ldraw"] == "3626cpb1234"  # the author's own keyword, not a guess
    catalogued({})  # a print nothing catalogues keeps its number and nothing more
    assert "part" not in {i["deco"]: i for i in ldd.deco_dicts(ldd.designs()["3626"])}["1001"]


def test_a_print_is_only_named_when_the_mould_agrees(db, catalogued):
    """A few decoration ids collide with the design id of an unrelated plain part. Taking
    the name would also claim the LDraw library has a print it does not have."""
    head = {"element": "6017976", "part": "3626cpr1083", "color": "Yellow", "name": "Minifig Head Print"}
    catalogued({"1001": ({**head, "part": "93088pr0006", "name": "Windscreen Print"},)})
    assert "part" not in {i["deco"]: i for i in ldd.deco_dicts(ldd.designs()["3626"])}["1001"]
    # 88475 is one of the numbers 3626's own XML says the mould is also known by
    catalogued({"1001": ({**head, "part": "88475pr0002"},)})
    assert {i["deco"]: i for i in ldd.deco_dicts(ldd.designs()["3626"])}["1001"]["part"] == "88475pr0002"


def test_a_part_with_no_rebrickable_keyword_is_not_claimed(db, catalogued, library):
    from tex2ldraw import ldraw_lib
    catalogued({"1001": ({"element": "6017976", "part": "3626cpr1083", "color": "Yellow", "name": "Head"},)})
    library([("3626cpb1234", "Some Other Head Pattern", "3626cpr9999")])
    assert ldraw_lib.part_for("3626cpr1083") is None
    assert {i["deco"]: i for i in ldd.deco_dicts(ldd.designs()["3626"])}["1001"]["ldraw"] == ""


def test_the_obj_loads_as_a_geomdump(db):
    from tex2ldraw.geomdump import load_obj, obj_path
    ldd.import_design("3626")
    path = obj_path("ldd-3626")
    assert path == ldd.obj_file("3626")
    face = load_obj(path)["VME_19003626_LDD_Surface1_1"]
    assert len(face.tris) == 2 and face.uvs.shape == (2, 3, 2)
    # the surface is 1 LDD unit across: a centimetre, which is 25 of LDraw's 0.4 mm units
    assert face.tris[:, :, 0].max() - face.tris[:, :, 0].min() == pytest.approx(25.0)
