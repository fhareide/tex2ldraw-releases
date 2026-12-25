"""LDraw Part Studio: the release file picked, parts handed to a running window, the address file."""
import json
import socket
import threading

import pytest

from tex2ldraw import partstudio


def _release(url=partstudio.DOWNLOADS + "v0.2.0/x", digest="sha256:" + "a" * 64):
    names = ["ldraw-part-studio-0.2.0-linux-x86_64.tar.gz", "ldraw-part-studio-0.2.0-macos-universal.dmg",
             "ldraw-part-studio-0.2.0-windows-x86_64.zip"]
    return {"tag_name": "v0.2.0", "assets": [{"name": n, "size": 3, "digest": digest, "browser_download_url": url}
                                             for n in names]}


def test_the_file_for_each_system_is_picked():
    for plat, want in (("win32", "windows"), ("darwin", "macos"), ("linux", "linux")):
        r = partstudio.pick(_release(), plat)
        assert want in r["name"] and r["version"] == "0.2.0" and r["sha256"] == "a" * 64


def test_a_download_from_elsewhere_or_without_a_checksum_is_refused():
    with pytest.raises(ValueError):
        partstudio.pick(_release(url="https://example.com/x"), "win32")
    with pytest.raises(ValueError):
        partstudio.pick(_release(digest=""), "win32")


def _fake_part_studio(tmp_path, monkeypatch, token="t0ken"):
    """A listener answering as Part Studio's single.rs does; the lines it got."""
    monkeypatch.setattr(partstudio, "settings_dir", lambda plat=None: str(tmp_path))
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    (tmp_path / "instance.json").write_text(json.dumps({"port": srv.getsockname()[1], "token": token}))
    got = []

    def serve():
        c, _ = srv.accept()
        f = c.makefile("rw", encoding="utf-8")
        got.append(f.readline().strip())
        if got[0] == token:
            got.append(json.loads(f.readline()))
            f.write("ok\n")
            f.flush()
        c.close()
        srv.close()
    threading.Thread(target=serve, daemon=True).start()
    return got


def test_parts_go_to_the_running_window(tmp_path, monkeypatch):
    got = _fake_part_studio(tmp_path, monkeypatch)
    part = tmp_path / "a.dat"
    part.write_text("0 a\n")
    assert partstudio.open_parts([str(part)], popen=lambda *a, **k: pytest.fail("started a new one")) == "sent"
    assert got == ["t0ken", {"open": [str(part)]}]


def test_with_none_running_the_program_is_started(tmp_path, monkeypatch):
    monkeypatch.setattr(partstudio, "settings_dir", lambda plat=None: str(tmp_path))  # no instance.json
    monkeypatch.setenv("LDRAW_PART_STUDIO", "ps.exe")
    started = []
    assert partstudio.open_parts(["a.dat"], popen=lambda args, **k: started.append(args)) == "started"
    assert started[0][0] == "ps.exe" and started[0][1].endswith("a.dat")


def test_the_address_file_is_only_removed_by_its_writer(tmp_path, monkeypatch):
    monkeypatch.setattr(partstudio, "instance_file", lambda: str(tmp_path / "instance.json"))
    mine = partstudio.announce(1234)
    assert json.loads((tmp_path / "instance.json").read_text())["port"] == 1234
    (tmp_path / "instance.json").write_text('{"port": 99}')  # a tex2ldraw started later
    partstudio.withdraw(mine)
    assert (tmp_path / "instance.json").exists()
    partstudio.withdraw('{"port": 99}')
    assert not (tmp_path / "instance.json").exists()


def test_a_mould_goes_over_as_its_mesh(tmp_path, monkeypatch):
    """The plain part is made in Part Studio, from the OBJ it knows as tex2ldraw's (usemtl ldraw_)."""
    from tex2ldraw import geomdump, handover
    src = tmp_path / "123.obj"
    src.write_text("o Shell\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    monkeypatch.setattr(geomdump, "obj_path", lambda stem, root=None: str(src) if stem == "123" else None)
    out = handover.mould_obj("123", "30/01b", str(tmp_path / "out"))
    text = open(out, encoding="utf-8").read()
    assert out.endswith("3001b.obj") and "usemtl ldraw_16" in text and "f 3 2 1" in text
    for bad in ("", "124", "../123"):
        with pytest.raises(FileNotFoundError):
            handover.mould_obj(bad, "", str(tmp_path / "out"))


def test_a_mesh_is_handed_over_once_the_window_is_up(tmp_path, monkeypatch):
    """Part Studio reads a file it is started with as LDraw text; only a running window imports an OBJ."""
    monkeypatch.setattr(partstudio, "find", lambda *a: "studio")
    monkeypatch.setattr(partstudio, "settings_dir", lambda plat=None: str(tmp_path))
    mesh, started, got = str(tmp_path / "m.obj"), [], []

    def popen(args, **kw):
        started.append(args)
        got.append(_fake_part_studio(tmp_path, monkeypatch))
    assert partstudio.open_parts([mesh], popen=popen) == "started"
    assert started == [["studio"]] and got[0] == ["t0ken", {"open": [mesh]}]
    (tmp_path / "instance.json").unlink()
    with pytest.raises(ValueError, match="0.3.0"):  # one too old to answer
        partstudio.open_parts([mesh], popen=lambda *a, **k: None, wait=0.0)
