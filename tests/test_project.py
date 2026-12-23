"""Projects: pieces from textures, states, saving and reopening."""
import os

import pytest

from tex2ldraw import project
from tex2ldraw.project import Project

TORSO = ["1000023_0_VME_11003626_2DP_Front_1.png", "1000023_0_VME_11003626_2DP_Back_1.png"]
LEGS = ["1000352_1_VME_11003816_2DP_Front_1.png", "1000352_2_VME_11003817_2DP_Front_1.png"]


def test_pieces_from_textures(tmp_path):
    p = Project.open(str(tmp_path), create=True)
    added = p.add_textures(TORSO + LEGS, {"element": "6345678", "name": "Torso"}, {"sku": "10305"})
    assert added == ["1000023_0_11003626", "1000352_1_11003816", "1000352_2_11003817"]
    torso = p.item("1000023_0_11003626")
    assert torso["textures"] == sorted(TORSO) and torso["design"] == "11003626" and torso["decoration"] == "1000023"
    assert torso["name"] == "Torso" and p.data["sources"] == [{"sku": "10305"}]
    # fetching again adds nothing and keeps the work done
    p.update("1000023_0_11003626", settings={"colors": 8})
    assert p.add_textures(TORSO, source={"sku": "10305"}) == []
    assert p.item("1000023_0_11003626")["settings"] == {"colors": 8} and len(p.data["sources"]) == 1
    assert p.item("1000023_0_11003626")["name"] == "Torso"  # a caller with no name leaves it alone
    # a piece imported before the lookup knew the name takes the better one on a reimport
    p.add_textures(TORSO, {"name": "Torso with Spacesuit Print", "part": "973pr1234"})
    assert p.item("1000023_0_11003626")["name"] == "Torso with Spacesuit Print"
    assert p.item("1000023_0_11003626")["part"] == "973pr1234"
    assert p.item("1000023_0_11003626")["element"] == "6345678"  # and keeps what it already knew


def test_states(tmp_path):
    p = Project.open(str(tmp_path), create=True)
    key = p.add_textures(TORSO)[0]
    assert p.state(p.item(key)) == "todo"
    out = os.path.join(p.parts_dir, "3626p01.dat")
    open(out, "w").close()
    it = p.mark_exported(key, out, {"colors": 8, "side": "Front"})
    assert it["export"]["file"] == "parts/3626p01.dat" and p.state(it) == "done"
    p.update(key, settings={"colors": 8, "side": "Back"})  # only the side on screen changed
    assert p.state(it) == "done"
    p.update(key, settings={"colors": 10, "side": "Back"})
    assert p.state(it) == "outdated"
    os.remove(out)
    assert p.state(it) == "missing"
    p.update(key, status="skipped")
    assert p.state(it) == "skipped"
    p.update(key, status="todo")  # unskipped: still has its export
    assert it["status"] == "exported"
    assert p.counts() == {"todo": 0, "done": 0, "outdated": 0, "missing": 1, "skipped": 0, "total": 1}
    with pytest.raises(ValueError):
        p.update(key, status="nope")


def test_reopen_and_remove(tmp_path):
    p = Project.open(str(tmp_path), create=True)
    p.add_textures(TORSO + LEGS)
    p.remove(["1000352_1_11003816"])
    q = Project.open(str(tmp_path))
    assert [it["key"] for it in q.items] == ["1000023_0_11003626", "1000352_2_11003817"]
    assert q.name == tmp_path.name and os.path.isdir(q.parts_dir)
    with pytest.raises(FileNotFoundError):
        Project.open(str(tmp_path / "nothing"))


def test_assembly(tmp_path):
    p = Project.open(str(tmp_path), create=True)
    p.add_textures(LEGS, source={"sku": "10305"})
    assert p.item("1000352_1_11003816")["source"] == "10305"
    stored = p.set_assembly({"legright": {"key": "1000352_1_11003816"}, "legleft": {"key": "1000352_2_11003817"},
                             "hips": {"plain": True, "color": 1}, "head": {"key": "not in the project"},
                             "armright": {"none": True}})  # left empty on purpose: kept, so it is not filled in
    assert set(stored) == {"legright", "legleft", "hips", "armright"}
    p.remove(["1000352_1_11003816"])  # a removed piece leaves its slot
    assert Project.open(str(tmp_path)).assembly == {"legleft": {"key": "1000352_2_11003817"},
                                                    "hips": {"plain": True, "color": 1}, "armright": {"none": True}}


def test_recent(tmp_path, monkeypatch):
    monkeypatch.setenv("TEX2LDRAW_CONFIG", str(tmp_path / "cfg" / "settings.json"))
    a, b = tmp_path / "a", tmp_path / "b"
    Project.open(str(a), create=True)
    Project.open(str(b), create=True)
    project.remember(str(a))
    project.remember(str(b))
    project.remember(str(a))
    assert project.recent() == [str(a), str(b)] and project.last() == str(a)
    project.remember(None)
    assert project.last() is None and project.recent() == [str(a), str(b)]


def test_named_project(tmp_path):
    assert project.folder_name("10305 Lion Knights' Castle") == "10305 Lion Knights' Castle"
    assert project.folder_name('75313 AT-AT: "UCS" / big.') == "75313 AT-AT UCS big"
    assert project.folder_name(" ?* ") == "tex2ldraw project"
    p = Project.open(str(tmp_path / project.folder_name("10305 Lion Knights' Castle")), create=True, name="10305 Lion Knights' Castle")
    assert Project.open(p.folder).name == "10305 Lion Knights' Castle"


def test_save_waits_for_a_locked_file(tmp_path, monkeypatch):
    p = Project.open(str(tmp_path), create=True)
    real, calls = os.replace, []

    def locked(a, b):  # Dropbox holding the file for the first two tries
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError(5, "Access is denied")
        real(a, b)
    monkeypatch.setattr(project.os, "replace", locked)
    p.add_textures(TORSO)
    assert len(calls) == 3 and len(Project.open(str(tmp_path)).items) == 1


def test_per_side_colour_counts_hash():
    old = {"colors": 6, "colorsAuto": False, "sides": {"Front": {"image": "f"}, "Back": {"image": "b"}}}
    same = {"colors": 6, "colorsAuto": False, "sides": {"Front": {"image": "f", "colors": 6, "colorsAuto": False},
                                                        "Back": {"image": "b", "colors": 6, "colorsAuto": False}}}
    # faces that agree hash as before per-face counts: a part saved then stays done
    assert project.settings_hash(same) == project.settings_hash(old)
    front = {"colors": 6, "colorsAuto": False, "side": "Front",
             "sides": {"Front": {"image": "f", "colors": 6, "colorsAuto": False},
                       "Back": {"image": "b", "colors": 3, "colorsAuto": True}}}
    back = dict(front, colors=3, colorsAuto=True, side="Back")
    # different counts per face: which face is on screen doesn't change the hash, a face's count does
    assert project.settings_hash(front) == project.settings_hash(back) != project.settings_hash(old)
    other = dict(front, sides={**front["sides"], "Back": {"image": "b", "colors": 2, "colorsAuto": False}})
    assert project.settings_hash(other) != project.settings_hash(front)


# -- the home page: sets, single parts, taking things off the list ------------
@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TEX2LDRAW_CONFIG", str(tmp_path / "cfg" / "settings.json"))
    monkeypatch.setenv("TEX2LDRAW_WORK", str(tmp_path))
    monkeypatch.setattr(project.config, "_cache", None)
    yield tmp_path
    project.config._cache = None


def test_removed_part_keeps_its_settings(tmp_path):
    p = Project.open(str(tmp_path), create=True)
    torso, leg, _ = p.add_textures(TORSO + LEGS)
    out = os.path.join(p.parts_dir, "a.dat")
    open(out, "w").close()
    p.mark_exported(torso, out, {"colors": 8})
    p.remove([torso])
    p = Project.open(str(tmp_path))
    assert [it["key"] for it in p.items][0] == leg and os.path.isfile(out)
    assert p.restore([torso, "nothing"]) == [torso]
    assert p.item(torso)["settings"] == {"colors": 8} and p.state(p.item(torso)) == "done"
    # added again instead of undone: as it was too, and new to the list
    p.remove([torso])
    assert p.add_textures(TORSO, {"name": "Torso"}) == [torso]
    assert p.item(torso)["settings"] == {"colors": 8} and p.item(torso)["name"] == "Torso"
    assert p.data["removed"] == {}


def test_set_listing(tmp_path):
    p = Project.open(str(tmp_path), create=True)
    assert p.kind == "project" and p.unfetched() == []
    p.set_listing("10305", [{"key": "a", "pieces": ["1000023_0_11003626"], "name": "Torso"},
                            {"key": "b", "pieces": ["1000352_1_11003816", "1000352_2_11003817"], "name": "Legs"},
                            {"key": "c", "pieces": ["1000352_1_11003816", "1000352_2_11003817"], "name": "Legs, red"}])
    assert p.kind == "set" and p.sku == "10305"
    assert [e["key"] for e in p.unfetched()] == ["a", "b"]  # one print, two colours: one piece
    keys = p.add_textures(LEGS)
    assert [e["key"] for e in p.unfetched()] == ["a"]
    p.remove(["set:a", *keys])  # not fetched yet, and fetched: neither comes back as missing
    assert p.unfetched() == [] and p.items == []
    p.restore(["set:a"])
    assert [e["key"] for e in p.unfetched()] == ["a"]


def test_home_list(home):
    dirs = [str(home / str(i)) for i in range(12)]
    for d in dirs:
        Project.open(d, create=True)
        project.remember(d)
    assert project.listed() == dirs[::-1]  # all of them, not the ten last opened
    project.remember(dirs[3])  # opening one does not move it
    assert project.listed() == dirs[::-1]
    at = project.unlist(dirs[3])
    assert dirs[3] not in project.listed() and project.last() is None and os.path.isdir(dirs[3])
    project.relist(dirs[3], at)
    assert project.listed() == dirs[::-1]


def test_home_list_starts_with_the_recent_ones(home):
    a, b = str(home / "a"), str(home / "b")
    for d in (a, b):
        Project.open(d, create=True)
    os.makedirs(home / "cfg", exist_ok=True)
    (home / "cfg" / "projects.json").write_text(__import__("json").dumps({"recent": [a, b], "last": a}))
    assert project.listed() == [a, b]
    project.unlist(a)
    assert project.listed() == [b]


def test_single_parts(home):
    assert project.singles() is None
    p = project.singles(create=True)
    project.remember(p.folder)
    assert p.kind == "singles" and project.listed() == [] and p.name == project.SINGLES
    assert p.parts_dir == os.path.abspath(project.config.get("out_dir"))
    assert project.singles().folder == p.folder


def test_find_set(home):
    old, mine = str(home / "10305 Castle"), str(home / "knights")
    for d in (old, mine):
        Project.open(d, create=True).add_textures(TORSO, source={"sku": "10305"})
        project.remember(d)
    assert project.find_set("10305") == old  # one from before, named after the set; not a list of one's own
    new = project.free_folder(str(home), "10305 Castle")
    assert new.endswith("10305 Castle 2")
    Project.open(new, create=True).set_listing("10305", [])
    project.remember(new)
    project.unlist(new)
    assert project.find_set("10305") == new and project.find_set("1") is None


def test_app_home(home, monkeypatch):
    """A set added is a card with its whole list; what is shown is not what is open."""
    from types import SimpleNamespace as NS
    from tex2ldraw.ui import server
    part = NS(decoration=[(TORSO[0][:-4], None, None), (TORSO[1][:-4], None, None)], design="3626")
    els = [NS(key="t", decorated=True, parts=[part]), NS(key="plain", decorated=False, parts=[])]
    ba = server.builder_app
    monkeypatch.setattr(ba, "catalog", lambda: NS(sets={"10305": {"name": "Castle"}}, elements={}))
    monkeypatch.setattr(ba, "set_elements", lambda sku: els)
    monkeypatch.setattr(ba, "set_stickers", lambda sku: [])
    monkeypatch.setattr(ba, "element_dict", lambda e, cat: {"key": e.key, "name": "Torso", "element": "63", "part": "973pr1", "color": "Red"})
    monkeypatch.setattr(ba, "ldraw_parts", lambda: {"973pr1": "973p01"})
    app = server.App.__new__(server.App)
    app.project, app._cards, app._dirs, app._files, app._color_by_name = None, {}, {}, [], {}
    app._part_label = lambda d: d or ""
    assert app.api_home() == {"singles": None, "sets": [], "textures": 0, "moved": 0, "earlier": False}
    one = app.api_home_singles()["project"]
    got = app.api_home_set({"sku": "10305"})["project"]
    assert got["kind"] == "set" and got["name"] == "10305 Castle" and got["folder"].startswith(str(home / "projects"))
    assert [(u["fetch"], u["ldraw"], u["name"]) for u in got["unfetched"]] == [("t", "973p01", "Torso")]
    assert app.api_project({"folder": [one["folder"]]})["project"]["kind"] == "singles"
    assert app.project.folder == got["folder"]  # only shown, not opened
    # work on a part of the one that is not open is kept there
    key = project.singles().add_textures(TORSO)[0]
    assert app.api_project_item({"key": key, "folder": one["folder"], "settings": {"colors": 3}})["item"]["settings"] == {"colors": 3}
    assert app.api_project_item({"key": key, "folder": got["folder"], "settings": {}}) == {"stale": True}
    h = app.api_home()
    assert [i["state"] for i in h["singles"]["items"]] == ["todo"] and h["sets"][0]["sku"] == "10305"
    j = app.api_home_unlist({"folder": got["folder"]})
    assert j["was_open"] and j["sets"] == [] and app.project is None and os.path.isdir(got["folder"])
    # adding the set again is the same project
    assert app.api_home_set({"sku": "10305"})["project"]["folder"] == got["folder"]
    assert len(app.api_home()["sets"]) == 1


def test_stickers_leave_the_shared_bases_alone(home, monkeypatch):
    from tex2ldraw.ui import server
    app = server.App.__new__(server.App)
    app.project = Project.open(str(home / "p"), create=True)
    app.project.add_textures(["6586448_01.png"], {"design": "sticker-6586448"})
    assert app.api_families() == {"families": [], "made": []}


def test_work_from_before_the_home_page_is_found(home, monkeypatch):
    """Projects no longer among the latest, and prints saved without a project, come on the list where they are."""
    from tex2ldraw.ui import server
    out = home / "out"
    (out / "s").mkdir(parents=True)
    monkeypatch.setenv("TEX2LDRAW_WORK", str(out))  # parts were saved right in the work folder
    for n in ("shown", "forgotten", "off"):
        Project.open(str(home / "old" / n), create=True)
    project._write_recent({"last": None, "recent": [str(home / "old" / "shown"), str(home / "old" / "off")]})
    project.unlist(str(home / "old" / "off"))
    tile = "1001491_0_VME_11098138_LEG_deko_1.png"
    (out / "my torso.dat").write_text("0 Minifig Torso with Lion\n0 Name: x\n0 // Front pattern from " + TORSO[0] + "\n3 16 0 0 0 1 0 0 0 0 1\n")
    (out / "my torso.dat").with_name("s").joinpath("my torsos01.dat").write_text("0 half\n")
    (out / "98138p1001491.dat").write_text("0 Tile with Log\n")
    (out / "3001.dat").write_text("0 Brick  2 x  4\n")
    app = server.App.__new__(server.App)
    app.project, app._cards, app._color_by_name = None, {}, {}
    app._files = TORSO + [tile]
    app._dirs = {f: "x" for f in app._files}
    app._part_label = lambda d: d or ""
    app._item_design = lambda it: it["design"]
    monkeypatch.setattr(server.builder_app, "ldraw_parts", lambda: {})
    assert app.api_home()["earlier"] is False
    h = app.api_home_earlier({})
    assert h["found"] == {"projects": 1, "parts": 2, "problem": ""} and h["earlier"] is True
    assert [os.path.basename(c["folder"]) for c in h["sets"]] == ["shown", "forgotten"]
    assert {i["name"]: i["state"] for i in h["singles"]["items"]} == {"Minifig Torso with Lion": "done", "Tile with Log": "done"}
    p = project.singles()
    torso = next(it for it in p.items if it["name"].startswith("Minifig"))
    assert torso["textures"] == sorted(TORSO) and p.export_path(torso) == str(out / "my torso.dat")
    # nothing twice, and one taken off the list stays off
    p.remove([torso["key"]])
    assert app.api_home_earlier({})["found"] == {"projects": 0, "parts": 0, "problem": ""}
    # asked for by folder, a project taken off the list comes back too
    assert app.api_home_earlier({"folder": str(home / "old")})["found"]["projects"] == 1
    # settings of its own change nothing until it is saved again; the old file is kept then
    key = p.items[0]["key"]
    p.update(key, settings={"colors": 3})
    assert p.state(p.item(key)) == "done"
    copy = server.App._keep_earlier(str(out / "my torso.dat"))
    assert open(copy).read().startswith("0 Minifig Torso") and (out / "earlier" / "s" / "my torsos01.dat").exists()
    p.mark_exported(key, str(out / "98138p1001491.dat"), {"colors": 3})
    assert "linked" not in p.item(key)["export"]


def test_single_parts_and_projects_have_a_folder_each(home):
    cfg = project.config
    assert (cfg.get("out_dir"), cfg.projects_dir()) == (str(home / "Single parts"), str(home / "projects"))
    p = project.singles(create=True)
    assert p.folder == p.parts_dir == str(home / "Single parts")
    key = p.add_textures(TORSO)[0]
    dat = home / "Single parts" / "a.dat"
    dat.write_text("0 a")
    p.mark_exported(key, str(dat), {})
    project.remember(p.folder)
    # another folder in Settings: the list goes along, the saved part stays and is still found
    cfg.save({"out_dir": str(home / "mine")})
    q = project.singles()
    assert q.folder == str(home / "mine") == project.last() and q.state(q.item(key)) == "done"
    assert dat.exists() and not (home / "Single parts" / project.FILE).exists()
    # a project's own folder is not taken over
    Project.open(str(home / "proj"), create=True)
    cfg.save({"out_dir": str(home / "proj")})
    assert project.singles().folder == str(home / "proj" / "Single parts")
    assert Project.open(str(home / "proj")).kind == "project"


def test_earlier_work_waits_for_a_save_folder_that_is_away(home, monkeypatch):
    """The parts folder is on a drive that isn't connected: projects are listed, and parts are looked for again."""
    from tex2ldraw.ui import server
    (home / "a.dat").write_text("0 Minifig Torso with Lion\n0 // Front pattern from " + TORSO[0] + "\n")
    Project.open(str(home / "projects" / "p"), create=True)
    (home / "drive").write_text("not a folder")  # so nothing can be made in it
    project.config.save({"out_dir": str(home / "drive" / "parts")})
    app = server.App.__new__(server.App)
    app.project, app._cards, app._color_by_name, app._files, app._dirs = None, {}, {}, TORSO, {f: "x" for f in TORSO}
    app._part_label = lambda d: d or ""
    app._item_design = lambda it: it["design"]
    monkeypatch.setattr(server.builder_app, "ldraw_parts", lambda: {})
    h = app.api_home_earlier({})
    assert h["found"]["projects"] == 1 and "can't be used" in h["found"]["problem"] and h["earlier"] is False
    (home / "drive").unlink()  # connected
    (home / "drive" / "parts").mkdir(parents=True)
    h = app.api_home_earlier({})
    assert h["found"] == {"projects": 0, "parts": 1, "problem": ""} and h["earlier"] is True


def test_parts_in_the_old_default_folder_move_to_the_single_parts(home):
    (home / "s").mkdir()
    (home / "textures").mkdir()
    (home / "a.dat").write_text("0 a\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\as01.dat\n0 !TEXMAP START PLANAR 0 0 0 1 0 0 0 1 0 pic.png\n")
    (home / "s" / "as01.dat").write_text("0 half")
    (home / "textures" / "pic.png").write_text("x")
    (home / "textures" / "own.png").write_text("not of a part")
    (home / "projects" / "p").mkdir(parents=True)
    p = project.singles(create=True)
    p.link({project.piece_key(TORSO[0]): {"file": str(home / "a.dat"), "title": "a", "textures": TORSO, "at": 0}})
    new = home / "Single parts"
    # one in the way: all stay, and nothing is written over
    (new / "s").mkdir()
    (new / "s" / "as01.dat").write_text("0 another")
    assert project.move_saved() == 0
    assert (home / "a.dat").exists() and (new / "s" / "as01.dat").read_text() == "0 another" and not (new / "a.dat").exists()
    (new / "s" / "as01.dat").unlink()
    assert project.move_saved() == 1
    assert (new / "a.dat").exists() and (new / "s" / "as01.dat").read_text() == "0 half" and (new / "textures" / "pic.png").exists()
    assert not (home / "a.dat").exists() and not (home / "s").exists()
    assert [f.name for f in (home / "textures").iterdir()] == ["own.png"] and (home / "projects" / "p").exists()
    q = project.singles()
    assert q.export_path(q.items[0]) == str(new / "a.dat") and q.state(q.items[0]) == "done"
    (home / "later.dat").write_text("0 b")  # once only
    assert project.move_saved() == 0 and (home / "later.dat").exists()


def test_a_save_folder_of_ones_own_is_not_moved(home):
    (home / "a.dat").write_text("0 a")
    project.config.save({"out_dir": str(home / "mine")})
    assert project.move_saved() == 0 and (home / "a.dat").exists()
