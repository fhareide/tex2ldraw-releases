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
