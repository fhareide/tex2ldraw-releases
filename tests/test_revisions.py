"""Prints laid out for another revision of their mould's mesh (revisions.py)."""
import json

import pytest
from PIL import Image

from tex2ldraw import autoparts, bases, builder_app, config, geomdump, lego_parts, review, revisions
from tex2ldraw.ui.server import App

DESIGN = "11099999"
OLD, SAME, NEW = (f"{n}_0_VME_{DESIGN}_3DP_Paint_1.png" for n in ("1000001", "1000002", "1000003"))


def _obj(revision, flipped=False):
    vt = "vt 1 1\nvt 0 1\nvt 0 0\nvt 1 0\n" if flipped else "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
    return (f"# 99999;{revision} from the LEGO Builder app, metres, Y up, with UV1\no Shell\n"
            "v 0 0 0\nv 0.01 0 0\nv 0.01 0.01 0\nv 0 0.012 0\n" + vt + "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n")


MESHES = {"A": _obj("A"), "B": _obj("B"), "C": _obj("C", flipped=True)}


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The Library with a mould of revision A and prints for A, B (laid out alike) and C (not)."""
    monkeypatch.setattr(config, "config_path", lambda: str(tmp_path / "settings.json"))
    monkeypatch.setattr(config, "geomdump_dir", lambda: str(tmp_path / "dump"))
    monkeypatch.setattr(config, "builder_dir", lambda: str(tmp_path / "builder-app"))
    monkeypatch.setattr(config, "ldd_out_dir", lambda: str(tmp_path / "ldd"))
    index = {f[:-4].lower(): {"99999": {r}} for f, r in ((OLD, "A"), (SAME, "B"), (NEW, "C"))}
    monkeypatch.setattr(builder_app, "texture_moulds", lambda wait=True: index)
    monkeypatch.setattr(builder_app, "mould_revisions", lambda design: list(MESHES))
    fetched = []

    def fetch(design, revision):
        fetched.append(revision)
        path = tmp_path / "builder-app" / "GeomDump" / "OBJ" / f"{design}-rev{revision.lower()}.obj"
        path.write_text(MESHES[revision])
        return str(path)
    monkeypatch.setattr(builder_app, "import_revision", fetch)
    (tmp_path / "builder-app" / "GeomDump" / "OBJ").mkdir(parents=True)
    (tmp_path / "builder-app" / "GeomDump" / "OBJ" / "99999.obj").write_text(MESHES["A"])
    (tmp_path / "builder-app" / "textures").mkdir()
    for f in (OLD, SAME, NEW):
        img = Image.new("RGBA", (64, 64))
        img.paste((200, 0, 0, 255), (30, 30, 60, 60))
        img.save(tmp_path / "builder-app" / "textures" / f)
    a = App()
    a.fetched = fetched
    yield a
    for d in [d for d in lego_parts.BY_DESIGN if d.startswith(DESIGN)]:
        autoparts.unregister(d)


def test_each_print_goes_on_the_mesh_it_is_laid_out_for(app):
    assert app._tex_item(NEW)["unsettled"]
    new = app.api_autopart({"design": DESIGN, "image": NEW})
    assert (new["design"], new["part"]["part"]) == (f"{DESIGN}-revc", "99999-revc")
    assert "mesh revision C" in new["part"]["label"] and new["part"]["fit"]["revision"] == "C"
    for f in (OLD, SAME):  # B is laid out as A: no part of its own
        assert app.api_autopart({"design": DESIGN, "image": f})["design"] == DESIGN
    assert sorted(app.fetched) == ["B", "C"]  # each once, and the mould's other prints along
    assert "unsettled" not in app._tex_item(NEW) and app._tex_item(NEW)["design"] == f"{DESIGN}-revc"


def test_revisions_have_bases_and_files_of_their_own(app):
    app.api_autopart({"design": DESIGN, "image": OLD})
    app.api_autopart({"design": DESIGN, "image": NEW})
    assert {p["texture"] for p in bases.load("99999")["prints"]} == {OLD, SAME}
    assert {p["texture"] for p in bases.load("99999-revc")["prints"]} == {NEW}
    files = []
    for f in (OLD, NEW):
        d = revisions.design_for(f)[0]
        job = {"image": f, "surface": f"{lego_parts.BY_DESIGN[d].kind}-paint", "options": {}}
        _, _, faces, also = app._build({"jobs": [job], "name": "x.dat"})
        assert faces
        files.append({x["name"] for x in also if x["kind"] != "pattern subpart"})
    assert not files[0] & files[1]


def test_a_base_made_with_the_wrong_prints_is_made_again(app):
    app.api_autopart({"design": DESIGN, "image": OLD})
    b = bases.load("99999")
    bases.save("99999", {**b, "prints": b["prints"] + [{"texture": NEW, "used": True}]})
    assert app._ensure_base(DESIGN)
    assert NEW not in {p["texture"] for p in bases.load("99999")["prints"]}
    bases.save("99999", {**b, "auto": False, "prints": b["prints"] + [{"texture": NEW, "used": True}]})
    assert not app._ensure_base(DESIGN)  # the user's own is left alone


def test_the_user_picks_the_revision_of_a_print(app):
    got = app.api_revisions({"image": [OLD]})
    assert got == {"revisions": ["C", "B", "A"], "auto": "A", "chosen": "", "library": "A"}
    assert app.api_autopart_override({"design": DESIGN, "image": OLD, "revision": "C"})["design"] == f"{DESIGN}-revc"
    assert app.api_revisions({"image": [OLD]})["chosen"] == "C"
    assert app.api_autopart({"design": DESIGN, "image": SAME})["design"] == DESIGN  # that print only
    assert app.api_autopart_override({"design": f"{DESIGN}-revc", "image": OLD, "revision": ""})["design"] == DESIGN


def test_offline_the_print_opens_as_before(app, monkeypatch):
    def fail(*_):
        raise OSError("offline")
    monkeypatch.setattr(builder_app, "import_revision", fail)
    assert app.api_autopart({"design": DESIGN, "image": NEW})["design"] == DESIGN
    assert app._tex_item(NEW)["unsettled"]  # asked again the next time it is opened
    with pytest.raises(OSError):
        app.api_autopart_override({"design": DESIGN, "image": OLD, "revision": "C"})
    assert not app.api_revisions({"image": [OLD]})["chosen"]


def test_a_revision_follows_what_the_mould_is_pinned_to(app):
    autoparts.set_override(DESIGN, "original", None, (0, 1, 0))
    app.api_autopart({"design": DESIGN, "image": NEW})
    fit = autoparts.fit_report(f"{DESIGN}-revc")
    assert fit["override"] == "original" and fit["turn"] == [0, 1, 0]
    autoparts.set_override(f"{DESIGN}-revc")  # its own choice: automatic
    assert autoparts.fit_report(f"{DESIGN}-revc")["override"] is None


def test_an_ldraw_part_is_shared_under_names_of_its_own(app, monkeypatch):
    monkeypatch.setattr(autoparts, "check_ldraw", lambda d, p: p)
    monkeypatch.setattr(lego_parts, "fit", lambda spec, root=None: {
        "design": spec.design, "kind": spec.kind, "title": spec.title, "residual": 0.5, "common": [],
        "faces": {f: {"cells": [], "plain": [], "fill": [], "coverage": 1.0} for f, _ in spec.faces}})
    autoparts.set_override(DESIGN, "3846z")
    old, new = (app.api_autopart({"design": DESIGN, "image": f}) for f in (OLD, NEW))
    assert old["part"]["part"] == new["part"]["part"] == "3846z"
    assert lego_parts.BY_DESIGN[DESIGN].part != lego_parts.BY_DESIGN[f"{DESIGN}-revc"].part
    assert new["part"]["fit"]["chosen"] == "3846z"
    # the original model beside it is lined up with the library's part, studs and all
    asked = []
    mesh = geomdump.load_obj(geomdump.obj_path("99999-revc"))
    monkeypatch.setattr(geomdump, "part_mesh", lambda stem, part, *a, **k: (asked.append(part), (mesh, 0.1))[1])
    monkeypatch.setattr("tex2ldraw.ldraw_lib.stud_instances", lambda part: (asked.append(part), [])[1])
    assert app.api_original3d({"image": NEW, "design": f"{DESIGN}-revc"})["available"]
    assert set(asked) == {"3846z.dat"} and len(asked) == 3


def test_a_project_part_follows_its_print(app, tmp_path):
    app.api_project_open({"path": str(tmp_path), "create": True, "name": "p"})
    app.api_project_add({"textures": [NEW]})
    app.api_autopart({"design": DESIGN, "image": NEW})
    item = app.api_project()["project"]["items"][0]
    assert item["design"] == f"{DESIGN}-revc" and item["key"] == f"1000003_0_{DESIGN}"
    assert [f["stem"] for f in app.api_families()["families"]] == ["99999-revc"]


def test_review_reads_the_revision_a_print_is_for(app, monkeypatch, tmp_path):
    monkeypatch.setattr(review, "cache_dir", lambda: str(tmp_path / "review"))
    monkeypatch.setattr(review.lego, "brick", lambda d, r, *_: r)
    monkeypatch.setattr(builder_app, "obj_text", lambda r, studs=True: MESHES[r])
    first = lambda *a: open(review.mould_obj(*a)).readline()[:10]
    assert first("99999", "A") == first("99999") == "# 99999;A "
    assert first("99999", "C") == "# 99999;C "
    assert first("99999", "C") == "# 99999;C " and first("99999", "A") == "# 99999;A "


def _two(revision, apart):
    """Two quads side by side, their UV islands too, or (apart) the second one's in the opposite corner."""
    right = "vt 0.5 0\nvt 1 0\nvt 1 0.4\nvt 0.5 0.4\n" if apart else "vt 0.5 0.6\nvt 1 0.6\nvt 1 1\nvt 0.5 1\n"
    return (f"# 99999;{revision} from the LEGO Builder app, metres, Y up, with UV1\no Shell\n"
            "v 0 0 0\nv 0.01 0 0\nv 0.01 0.01 0\nv 0 0.01 0\nv 0.02 0 0\nv 0.02 0.01 0\n"
            "vt 0 0.6\nvt 0.5 0.6\nvt 0.5 1\nvt 0 1\n" + right +
            "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\nf 2/5 5/6 6/7\nf 2/5 6/7 3/8\n")


def test_a_print_the_index_names_no_revision_for_goes_where_it_is_whole(app, tmp_path, monkeypatch):
    """The dirt stains of the helmet 42861 (issue #67) are for its old mesh, but the part index does
    not say so; another print it is silent about is for the new one."""
    for r, apart in (("A", True), ("B", False), ("C", False)):
        monkeypatch.setitem(MESHES, r, _two(r, apart))
    (tmp_path / "builder-app" / "GeomDump" / "OBJ" / "99999.obj").write_text(MESHES["A"])
    monkeypatch.setattr(builder_app, "texture_moulds", lambda wait=True: {"other": {}})
    for f, box in ((OLD, (4, 4, 28, 20)), (NEW, (4, 4, 60, 20))):  # on the first quad alone, and across both
        img = Image.new("RGBA", (64, 64))
        img.paste((200, 0, 0, 255), box)
        img.save(tmp_path / "builder-app" / "textures" / f)
    assert revisions.design_for(NEW) == (DESIGN, False)
    assert revisions.settle(OLD) == DESIGN and not app.fetched  # whole on the mould's own: nothing to look for
    assert revisions.settle(NEW) == f"{DESIGN}-revc" and app.fetched == ["C", "B"]
    assert revisions.design_for(NEW) == (f"{DESIGN}-revc", True) and revisions.design_for(OLD) == (DESIGN, True)
    assert revisions.listing(NEW)["auto"] == "C"
    revisions.choose(NEW, "A")  # the user's own choice still goes first
    assert revisions.design_for(NEW) == (DESIGN, True)
