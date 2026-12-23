"""Parts fitted on demand: placeholder decoration triangles, the fit report, the user's override."""
import json
import os

import numpy as np
import pytest

from tex2ldraw import autoparts, config, geomdump, lego_parts
from tex2ldraw.geomdump import FaceMesh
from tex2ldraw.ldraw_lib import find_file, flatten_part

OBJ = """o VME_x_Front_1
v 0 0 0
v 0.01 0 0
v 0.01 0.01 0
v 0 0.01 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3
f 1/1 3/3 4/4
o Shell
f 1/1 3/3 2/2
"""


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Settings, cache and GeomDump folders in tmp_path.

    obj_path searches the fetched-parts folders too, so those move here as well:
    otherwise a mould the user has really fetched answers for a design in the test.
    """
    monkeypatch.setattr(config, "config_path", lambda: str(tmp_path / "settings.json"))
    monkeypatch.setattr(config, "geomdump_dir", lambda: str(tmp_path / "dump"))
    monkeypatch.setattr(config, "builder_dir", lambda: str(tmp_path / "builder-app"))
    monkeypatch.setattr(config, "ldd_out_dir", lambda: str(tmp_path / "ldd"))
    return tmp_path


def _obj(root, stem="x"):
    (root / "OBJ").mkdir(parents=True, exist_ok=True)
    (root / "OBJ" / f"{stem}.obj").write_text(OBJ)


@pytest.mark.skipif(not find_file("3005.dat"), reason="needs the LDraw library")
def test_zero_uv_placeholders_do_not_take_the_part():
    # LEGO's decoration object is sometimes a whole copy of the part with UVs on the printed side only
    # (2449's Left): the rest must not claim the LDraw triangles or collapse their texture positions.
    tris = flatten_part("3005.dat").tris
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    front = (n[:, 2] / (np.linalg.norm(n, axis=1) + 1e-12) < -0.99) & (tris[:, :, 2] < -9.9).all(1)
    uvs = np.zeros((len(tris), 3, 2))
    uvs[front] = np.stack([(tris[front, :, 0] + 10) / 20, 1 - tris[front, :, 1] / 24], -1)
    spec = lego_parts.PartSpec("11003005", "test", "3005", "Brick 1 x 1", (("Front", "VME_test"),))
    entry = lego_parts._fit_aligned(spec, {"VME_test": FaceMesh(tris, uvs), "Shell": FaceMesh(tris, uvs)}, 0.0, 1.2)
    face = entry["faces"]["Front"]
    assert face["coverage"] > 0.95
    assert face["cells"], "every corner took a placeholder's collapsed UV"


def test_obj_stem_sees_an_obj_added_later(settings):
    assert autoparts.obj_stem("11002449") is None
    _obj(settings / "dump", "2449")
    assert autoparts.obj_stem("11002449") == "2449"


def _fake_fit(cover):
    def fit(spec, root=None):
        return {"design": spec.design, "kind": spec.kind, "title": spec.title, "residual": 0.5, "common": [],
                "faces": {f: {"cells": [], "plain": [], "fill": [], "coverage": cover} for f, _ in spec.faces}}
    return fit


def test_fit_report_and_override(settings, monkeypatch):
    _obj(settings / "dump")
    root, faces = str(settings / "dump"), (("Front", "VME_x_Front_1"),)
    monkeypatch.setattr(lego_parts, "fit", _fake_fit(0.2))
    monkeypatch.setattr(autoparts, "ldraw_candidates", lambda *stems: ["3005"])

    spec, entry = autoparts.fit_part("11000001", "x", faces, "T", root)  # too little of the print on 3005
    assert entry["original"] and entry["fit"]["chosen"] is None
    assert entry["fit"]["tried"][0]["coverage"] == {"Front": 0.2}
    assert "20%" in entry["fit"]["reason"]

    spec, entry = autoparts.fit_part("11000001", "x", faces, "T", root, "3005")  # the user's choice is taken anyway
    assert spec.part == "3005" and entry["fit"]["chosen"] == "3005" and not entry.get("original")

    spec, entry = autoparts.fit_part("11000001", "x", faces, "T", root, autoparts.ORIGINAL)
    assert entry["original"] and entry["fit"]["tried"] == []


@pytest.mark.skipif(not find_file("3005.dat"), reason="needs the LDraw library")
def test_set_override_checks_the_part(settings):
    with pytest.raises(FileNotFoundError):
        autoparts.set_override("11000001", "no-such-part")
    with pytest.raises(ValueError):  # 3005 carries the stored Brick 1 x 1 prints
        autoparts.set_override("11000001", "3005.dat")
    assert not (settings / "autoparts" / "overrides.json").exists()


def test_override_is_part_of_the_cache_key(settings, monkeypatch):
    _obj(settings / "dump")
    monkeypatch.setattr(autoparts, "obj_stem", lambda design: "x")
    monkeypatch.setattr(autoparts, "ldraw_candidates", lambda *stems: [])
    design = "11000002"
    try:
        autoparts.ensure(design, {"Front": "1_0_VME_x_Front_1.png"})
        cache = json.loads((settings / "autoparts" / f"{design}.json").read_text())
        assert cache["key"]["override"] is None
        assert "No LDraw part" in autoparts.fit_report(design)["reason"]
        assert autoparts.set_override(design, autoparts.ORIGINAL)
        assert autoparts.overrides() == {design: {"ldraw": "original", "stem": None, "turn": (0, 0, 0)}}
        assert autoparts.fit_report(design)["override"] == "original"
        assert autoparts.set_override(design, None)
        assert autoparts.overrides() == {} and autoparts.fit_report(design)["override"] is None
    finally:
        autoparts.unregister(design)


def test_overrides_read_the_shape_saved_before_the_obj_could_be_chosen(settings):
    (settings / "autoparts").mkdir()
    (settings / "autoparts" / "overrides.json").write_text(
        '{"11000001": "3005", "11000002": {"ldraw": null, "stem": "ldd-3626"}, "11000003": ""}')
    assert autoparts.overrides() == {"11000001": {"ldraw": "3005", "stem": None, "turn": (0, 0, 0)},
                                     "11000002": {"ldraw": None, "stem": "ldd-3626", "turn": (0, 0, 0)}}


def test_obj_sources_labels_every_folder_and_prefers_the_settings_one(settings):
    _obj(settings / "dump", "2449")          # the folder in the settings
    _obj(settings / "builder-app" / "GeomDump", "2449")
    _obj(settings / "builder-app" / "GeomDump", "3626")
    _obj(settings / "ldd" / "GeomDump", "ldd-3626")
    assert {s: src for s, (src, _) in geomdump.obj_sources().items()} == {
        "2449": "geomdump", "3626": "builder", "ldd-3626": "ldd"}
    assert geomdump.obj_sources()["2449"][1] == geomdump.obj_path("2449")


def test_a_chosen_stem_wins_over_the_one_found_by_number(settings, monkeypatch):
    _obj(settings / "dump", "2449")
    _obj(settings / "ldd" / "GeomDump", "ldd-3626")
    monkeypatch.setattr(autoparts, "ldraw_candidates", lambda *stems: [])
    design = "11002449"
    try:
        assert autoparts.ensure(design, {"Front": "1_0_VME_x_Front_1.png"}).dump == "2449"
        spec = autoparts.set_override(design, None, "ldd-3626")
        assert spec.dump == "ldd-3626"  # the print is now cut from LDD's geometry
        report = autoparts.fit_report(design)
        assert report["stem"] == "ldd-3626" and report["source"] == "ldd"
        assert report["stem_override"] == "ldd-3626"
        cache = json.loads((settings / "autoparts" / f"{design}.json").read_text())
        assert cache["key"]["stem"] == "ldd-3626"  # so the fit is cached per chosen OBJ
        assert autoparts.set_override(design, None, None).dump == "2449"
    finally:
        autoparts.unregister(design)


def test_a_turn_is_kept_and_refits_the_part(settings, monkeypatch):
    # Releases issue #19: an OBJ modelled facing another way than its LDraw part (32474's ball) is
    # turned by the user before the fit. The turn alone is an override, is in the cache key, and
    # reaches the fit as the spec's pose.
    _obj(settings / "dump")
    monkeypatch.setattr(autoparts, "obj_stem", lambda design: "x")
    monkeypatch.setattr(autoparts, "ldraw_candidates", lambda *stems: [])
    design = "11000004"
    try:
        autoparts.ensure(design, {"Front": "1_0_VME_x_Front_1.png"})
        spec = autoparts.set_override(design, None, None, [1, 0, 7])
        assert spec.turn == (1, 0, 3)
        assert autoparts.overrides() == {design: {"ldraw": None, "stem": None, "turn": (1, 0, 3)}}
        assert autoparts.fit_report(design)["turn"] == [1, 0, 3]
        cache = json.loads((settings / "autoparts" / f"{design}.json").read_text())
        assert cache["key"]["turn"] == [1, 0, 3] and cache["spec"]["turn"] == [1, 0, 3]
        assert autoparts.set_override(design, None, None).turn == (0, 0, 0)
        assert autoparts.overrides() == {}
    finally:
        autoparts.unregister(design)


def test_quarter_turns_turn_the_obj_before_the_fit(settings):
    _obj(settings / "dump")
    root = str(settings / "dump")
    R = geomdump.quarter_turns((1, 0, 0))
    assert np.allclose(R @ [0, 1, 0], [0, 0, 1]) and np.allclose(np.linalg.det(R), 1)
    assert np.allclose(geomdump.quarter_turns((0, 0, 0)), np.eye(3))
    assert np.allclose(geomdump.quarter_turns((4, 8, 0)), np.eye(3))
    plain = geomdump.load_obj(geomdump.obj_path("x", root))
    if not find_file("3005.dat"):
        return
    turned, *_ = geomdump._prepared("x", "3005.dat", root, 0.0, False, (1, 0, 0))
    for k in plain:
        assert np.allclose(turned[k].tris, plain[k].tris @ R.T)


def test_set_override_checks_the_stem(settings):
    with pytest.raises(FileNotFoundError):
        autoparts.set_override("11000001", None, "no-such-obj")
    assert not (settings / "autoparts" / "overrides.json").exists()


def test_the_original_part_box_lists_every_folder_and_puts_the_match_first(settings):
    from tex2ldraw.ui.server import App
    _obj(settings / "dump", "3001")
    _obj(settings / "builder-app" / "GeomDump", "13001")
    _obj(settings / "ldd" / "GeomDump", "ldd-3626")
    search = App.api_original_search
    assert [r["stem"] for r in search({"q": ["3001"]})] == ["3001", "13001"]  # a prefix beats a substring
    assert [(r["stem"], r["sourceName"]) for r in search({"q": [""]})] == [
        ("13001", "Builder app"), ("3001", "Bundled with the app"), ("ldd-3626", "LDD")]
    assert [r["stem"] for r in search({"q": [""], "limit": ["1"]})] == ["13001"]


def _png(colour, fmt="PNG"):
    import base64
    import io

    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (4, 4), colour).save(out, fmt)
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def test_an_imported_image_is_kept_as_a_library_texture(settings, monkeypatch):
    # releases: a custom part's image was kept for one run only, so its part couldn't go into a project
    from tex2ldraw.ui import server
    from tex2ldraw.ui.server import App
    monkeypatch.setattr(server.rebrickable, "prefetch_async", lambda designs: None)
    app = object.__new__(App)
    app.ldconfig, app._cache, app._lock, app._rows_gen = None, {}, __import__("threading").Lock(), 0
    app.reload()
    ref = app.api_upload({"data": _png("red"), "name": "My sticker.png"})["ref"]
    assert ref == "My sticker.png"
    assert app.image_path(ref) == os.path.join(autoparts.imported_dir(), ref)
    assert app.api_upload({"data": _png("red"), "name": "My sticker.png"})["ref"] == ref  # the same image again
    other = app.api_upload({"data": _png("blue"), "name": "My sticker.png"})["ref"]
    assert other != ref and other.startswith("My sticker-") and other.endswith(".png")
    jpg = app.api_upload({"data": _png("green", "JPEG"), "name": "photo.jpg"})["ref"]
    with open(app.image_path(jpg), "rb") as f:
        assert jpg == "photo.png" and f.read(4) == b"\x89PNG"
    app.reload()  # after a restart: still in the Library
    assert {ref, other, jpg} <= set(app._files)


def test_a_custom_part_takes_another_ldraw_part_or_mesh_and_keeps_its_name(settings, monkeypatch):
    # releases #53: the fit of a custom part could not be changed once it was imported
    import json
    root = autoparts.custom_root()
    os.makedirs(os.path.join(root, "OBJ"))
    obj = "o Print\nv 0 0 0\nv 0.01 0 0\nv 0 0 0.01\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"
    with open(os.path.join(root, "OBJ", "mine.obj"), "w") as f:
        f.write(obj)
    with open(os.path.join(root, "custom.json"), "w") as f:
        json.dump([{"name": "mine", "title": "Mine", "faces": [["Front", "Print"]], "ldraw": None}], f)
    monkeypatch.setattr(autoparts, "load_custom", lambda p: dict(p))
    assert autoparts.set_custom("mine", "3068b.dat")["ldraw"] == "3068b"
    assert autoparts.custom_parts()[0] == {"name": "mine", "title": "Mine", "faces": [["Front", "Print"]], "ldraw": "3068b"}
    assert autoparts.set_custom("mine", "original")["ldraw"] is None
    with pytest.raises(ValueError, match="no object Print"):
        autoparts.set_custom("mine", None, obj.replace("o Print", "o Other"))
    with open(os.path.join(root, "OBJ", "mine.obj")) as f:
        assert "o Print" in f.read()  # the mesh that did not fit was not written
    autoparts.set_custom("mine", "3068b", obj + "v 0.02 0.02 0.02\n")
    with open(os.path.join(root, "OBJ", "mine.obj")) as f:
        assert f.read().endswith("v 0.02 0.02 0.02\n")
    with pytest.raises(FileNotFoundError):
        autoparts.set_custom("nope", None)


def _parts_app():
    from tex2ldraw.ui.server import App
    app = object.__new__(App)
    app.project = None
    return app


def test_parts_builds_a_mould_the_app_fetched(settings):
    # the mesh is in the Builder app's folder only: the folder in the settings is not where Parts looks
    from tex2ldraw import plain_part
    _obj(settings / "builder-app" / "GeomDump", "4242")
    b = _parts_app()._plain({"stem": "4242"})
    assert b.name == "4242.dat" and b.stats["triangles_in"] == 1
    assert plain_part.build("4242", plain_part.Settings()).stats["triangles_in"] == 1


def test_parts_fetches_a_listed_mould_whose_mesh_is_no_longer_read(settings, monkeypatch):
    # 0.31.0 stopped reading the user's own Original geom folder. Parts lists the moulds built from
    # their original geometry from the cached fits, so it went on listing those fitted from that
    # folder, and each failed with "No OBJ for 35750 in the original geom folder": the app had never
    # fetched them (a fetch leaves out a mould whose OBJ is already found). The mesh is fetched now.
    from tex2ldraw import builder_app, plain_part
    (settings / "autoparts").mkdir()
    (settings / "autoparts" / "11207195.json").write_text(json.dumps({
        "key": {"stem": "35750", "root": str(settings / "my own GeomDump")}, "entry": {"original": True},
        "spec": {"design": "11207195", "part": "35750", "title": "Animal Head", "dump": "35750"}}))
    assert [p["stem"] for p in plain_part.parts()] == ["35750"]
    assert geomdump.obj_path("35750") is None
    fetched = []

    def import_brick(design, revision="", overwrite=False, studs=True):
        fetched.append(design)
        _obj(settings / "builder-app" / "GeomDump", design)
    monkeypatch.setattr(builder_app, "import_brick", import_brick)
    app = _parts_app()
    assert app._plain({"stem": "35750"}).stats["triangles_in"] == 1
    assert app._plain({"stem": "35750"}).name == "35750.dat" and fetched == ["35750"]  # fetched once

    # a mould the Builder app does not have says so, and one that is not its to fetch is not asked for
    def missing(design, *a, **k):
        fetched.append(design)
        raise LookupError(f"brick {design} is not in the Builder app")
    monkeypatch.setattr(builder_app, "import_brick", missing)
    with pytest.raises(FileNotFoundError, match="mould 99999.*Builder app"):
        app._plain({"stem": "99999"})
    with pytest.raises(FileNotFoundError, match="ldd-99999"):
        app._plain({"stem": "ldd-99999"})
    assert fetched == ["35750", "99999"]


def test_prints_fetches_the_mould_of_a_print_that_has_none_on_disk(settings, monkeypatch):
    # 0.31.0: a print the app fetched while its mould was found in the user's own Original geom
    # folder (so the mould was never fetched) could no longer be opened. It is listed as one to
    # open, and opening it fetches the mould from the Builder app, by the first number the app has.
    from tex2ldraw import builder_app
    from tex2ldraw.ui.server import App
    monkeypatch.setattr(autoparts, "ldraw_candidates", lambda *stems: [])
    monkeypatch.setattr(autoparts, "obj_stems", lambda design: ["204242", "4242"])
    design, asked = "11204242", []

    def import_brick(stem, revision="", overwrite=False, studs=True):
        asked.append(stem)
        if stem != "4242":
            raise LookupError(f"brick {stem} is not in the Builder app")
        _obj(settings / "builder-app" / "GeomDump", stem)
    monkeypatch.setattr(builder_app, "import_brick", import_brick)
    app = _parts_app()
    app._faces = {design: {"Front": "1_0_VME_x_Front_1.png"}}
    app._rows = []
    app._ensure_base, app._part_entry, app._partners = lambda d: False, lambda d: {"design": d}, lambda image, d: []
    assert App._fetchable(design) and not App._auto(design)
    assert "mould fetched when opened" in app._part_label(design)
    assert not App._fetchable("19004242") and not App._fetchable("custom-x") and not App._fetchable("sticker-1")
    try:
        assert app.api_autopart({"design": design})["part"] == {"design": design}
        assert asked == ["204242", "4242"] and lego_parts.BY_DESIGN[design].dump == "4242"
        assert not App._fetchable(design)
        app.api_autopart({"design": design})
        assert asked == ["204242", "4242"]  # not fetched again
    finally:
        autoparts.unregister(design)
    # none of its numbers in the Builder app: it says so
    monkeypatch.setattr(autoparts, "obj_stems", lambda design: ["209999"])
    with pytest.raises(FileNotFoundError, match="Builder app has none of 209999"):
        app.api_autopart({"design": "11209999"})
