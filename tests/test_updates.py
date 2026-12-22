from tex2ldraw import updates


def test_newer_compares_versions_as_numbers():
    assert updates.newer("0.23.10", "0.23.9") and updates.newer("v0.24", "0.23.10")
    assert not updates.newer("0.23.8", "0.23.8") and not updates.newer("0.23.7", "0.23.8")


def test_check_finds_this_systems_download():
    assets = [{"name": f"tex2ldraw-9.0.0-{k}", "browser_download_url": f"https://x/{k}", "size": 1}
              for k in ("linux-x86_64.tar.gz", "macos.dmg", "windows.exe")]
    assert updates.platform_asset(assets, "win32")["name"].endswith("windows.exe")
    assert updates.platform_asset(assets, "darwin")["name"].endswith("macos.dmg")
    assert updates.platform_asset(assets, "linux")["name"].endswith(".tar.gz")
    rel = {"tag_name": "v9.0.0", "body": "New things", "html_url": "https://github.com/x", "assets": assets}
    j = updates.check(force=True, fetch=lambda _t: rel)
    assert j["newer"] and j["latest"] == "9.0.0" and j["notes"] == "New things" and j["download"]


def test_check_says_when_github_cannot_be_reached():
    def fail(_t):
        raise OSError("offline")
    j = updates.check(force=True, fetch=fail)
    assert "error" in j and "newer" not in j


# -- the app replacing itself: a fake download, a temp folder, no network -----------------
import hashlib
import io
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

from tex2ldraw import progress

URL = f"https://github.com/{updates.REPO}/releases/download/v9.0.0/tex2ldraw-9.0.0-"


class FakeDownload(io.BytesIO):
    """What urlopen gives: read() in chunks, usable in a with."""


def info(data: bytes, name: str, **over) -> dict:
    return {"latest": "9.0.0", "download": URL + name, "name": "tex2ldraw-9.0.0-" + name, "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), **over}


def serve(data: bytes, asked: list | None = None):
    def opener(url, _timeout):
        if asked is not None:
            asked.append(url)
        return FakeDownload(data)
    return opener


def running_exe(tmp_path, name="My tex2ldraw.exe"):
    exe = tmp_path / "apps" / name
    exe.parent.mkdir()
    exe.write_bytes(b"old program")
    return exe


def test_check_reads_the_checksum_github_gives():
    sha = "ab" * 32
    rel = {"tag_name": "v9.0.0", "assets": [
        {"name": "tex2ldraw-9.0.0-windows.exe", "browser_download_url": "u", "size": 3, "digest": "sha256:" + sha},
        {"name": "tex2ldraw-9.0.0-macos.dmg", "browser_download_url": "u", "size": 3, "digest": "sha256:" + sha},
        {"name": "tex2ldraw-9.0.0-linux-x86_64.tar.gz", "browser_download_url": "u", "size": 3, "digest": "sha256:" + sha}]}
    assert updates.check(force=True, fetch=lambda _t: rel)["sha256"] == sha
    for a in rel["assets"]:
        a["digest"] = None
    assert updates.check(force=True, fetch=lambda _t: rel)["sha256"] == ""


def test_not_packaged_cannot_update_and_says_nothing():
    assert updates.can_update(frozen=False) == (False, "")
    with pytest.raises(updates.Refused):
        updates.install(info(b"x", "windows.exe"), opener=serve(b"x"), frozen=False)
    assert updates.cleanup(frozen=False) is None


def test_windows_update_keeps_the_name_and_moves_the_old_one_aside(tmp_path):
    exe, new, asked, steps = running_exe(tmp_path), b"new program" * 1000, [], []
    where = {"plat": "win32", "exe": str(exe), "frozen": True}
    assert updates.can_update(**where) == (True, "")
    path = updates.install(info(new, "windows.exe"), report=lambda *a: steps.append(a), opener=serve(new, asked), **where)
    assert os.path.samefile(path, exe) and exe.read_bytes() == new
    assert sorted(os.listdir(exe.parent)) == ["My tex2ldraw.exe", "My tex2ldraw.exe.old"]
    assert (exe.parent / "My tex2ldraw.exe.old").read_bytes() == b"old program"
    assert asked == [URL + "windows.exe"]
    assert steps[0][1] == len(new) and steps[-2][0] == len(new) and "place" in steps[-1][2]
    # the next start deletes the old one
    updates.cleanup(wait=0, **where).join()
    assert os.listdir(exe.parent) == ["My tex2ldraw.exe"]


@pytest.mark.parametrize("wrong", ["size", "sha256", "short"])
def test_a_wrong_download_changes_nothing(tmp_path, wrong):
    exe, new = running_exe(tmp_path), b"new program"
    j = info(new, "windows.exe")
    if wrong == "size":
        j["size"] += 1
    elif wrong == "sha256":
        j["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="size" if wrong != "sha256" else "checksum"):
        updates.install(j, opener=serve(new[:5] if wrong == "short" else new), plat="win32", exe=str(exe), frozen=True)
    assert exe.read_bytes() == b"old program" and os.listdir(exe.parent) == ["My tex2ldraw.exe"]


def test_a_release_without_checksum_or_from_elsewhere_is_refused(tmp_path):
    exe = running_exe(tmp_path)
    where = {"plat": "win32", "exe": str(exe), "frozen": True}
    for j in (info(b"x", "windows.exe", sha256=""), info(b"x", "windows.exe", download="https://example.com/x.exe"),
              info(b"x", "windows.exe", download=None)):
        with pytest.raises(updates.Refused):
            updates.install(j, opener=serve(b"x"), **where)
    assert os.listdir(exe.parent) == ["My tex2ldraw.exe"]


def test_cancelling_the_download_changes_nothing(tmp_path):
    exe, new = running_exe(tmp_path), b"new program"
    with pytest.raises(progress.Cancelled):
        updates.install(info(new, "windows.exe"), opener=serve(new), cancelled=lambda: True,
                        plat="win32", exe=str(exe), frozen=True)
    assert exe.read_bytes() == b"old program" and os.listdir(exe.parent) == ["My tex2ldraw.exe"]


def test_a_folder_that_cannot_be_written_to_is_refused(tmp_path, monkeypatch):
    exe = running_exe(tmp_path)
    monkeypatch.setattr(updates, "_writable", lambda folder: False)
    ok, why = updates.can_update(plat="win32", exe=str(exe), frozen=True)
    assert not ok and "cannot write" in why and "download" in why
    ok, why = updates.can_update(plat="linux", exe=str(exe), frozen=True)
    assert not ok and why


def test_an_old_version_that_cannot_be_deleted_yet_gets_another_name(tmp_path, monkeypatch):
    exe, new = running_exe(tmp_path), b"new program"
    stuck = str(exe) + ".old"
    open(stuck, "wb").write(b"older, still closing")
    remove = updates._remove
    monkeypatch.setattr(updates, "_remove", lambda p: False if p == stuck else remove(p))
    updates.install(info(new, "windows.exe"), opener=serve(new), plat="win32", exe=str(exe), frozen=True)
    assert exe.read_bytes() == new and open(stuck + "1", "rb").read() == b"old program"
    monkeypatch.setattr(updates, "_remove", remove)
    updates.cleanup(wait=0, plat="win32", exe=str(exe), frozen=True).join()
    assert os.listdir(exe.parent) == ["My tex2ldraw.exe"]


def test_a_failed_swap_puts_the_old_version_back(tmp_path, monkeypatch):
    exe, new = running_exe(tmp_path), b"new program"
    rename = os.rename

    def fail_second(a, b):
        if str(a).endswith(updates.NEW):
            raise PermissionError("in use")
        rename(a, b)
    monkeypatch.setattr(updates.os, "rename", fail_second)
    with pytest.raises(PermissionError):
        updates.install(info(new, "windows.exe"), opener=serve(new), plat="win32", exe=str(exe), frozen=True)
    assert exe.read_bytes() == b"old program" and os.listdir(exe.parent) == ["My tex2ldraw.exe"]


def test_linux_update_takes_the_program_out_of_the_archive(tmp_path):
    exe = running_exe(tmp_path, "tex2ldraw")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in (("../evil", b"no"), ("tex2ldraw", b"new linux program")):
            t = tarfile.TarInfo(name)
            t.size = len(data)
            tar.addfile(t, io.BytesIO(data))
    data = buf.getvalue()
    where = {"plat": "linux", "exe": str(exe), "frozen": True}
    updates.install(info(data, "linux-x86_64.tar.gz"), opener=serve(data), **where)
    assert exe.read_bytes() == b"new linux program"
    assert sorted(os.listdir(exe.parent)) == ["tex2ldraw", "tex2ldraw.old"] and not (tmp_path / "evil").exists()
    # an archive without the program changes nothing
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.addfile(tarfile.TarInfo("README"), io.BytesIO(b""))
    with pytest.raises(ValueError, match="no tex2ldraw"):
        updates.install(info(buf.getvalue(), "linux-x86_64.tar.gz"), opener=serve(buf.getvalue()), **where)
    assert exe.read_bytes() == b"new linux program"


def mac_app(folder, body=b"old app"):
    exe = folder / "tex2ldraw.app" / "Contents" / "MacOS" / "tex2ldraw"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(body)
    return exe


def fake_mac_tools(calls: list, fail: str = ""):
    """hdiutil attach "mounts" a new tex2ldraw.app in the mount point; ditto copies a folder."""
    def run(cmd, **_kw):
        calls.append(cmd[0] + " " + (cmd[2] if cmd[0] == "ditto" else cmd[1]))  # ditto: where it copies to
        if cmd[0] == fail:
            raise subprocess.CalledProcessError(1, cmd, stderr=b"no mountable file systems")
        if cmd[:2] == ["hdiutil", "attach"]:
            assert open(cmd[2], "rb").read() == b"disk image"
            mac_app(Path(cmd[cmd.index("-mountpoint") + 1]), b"new app")
        elif cmd[0] == "ditto":
            shutil.copytree(cmd[1], cmd[2])
        elif cmd[:2] == ["hdiutil", "detach"]:
            shutil.rmtree(os.path.join(cmd[2], "tex2ldraw.app"), ignore_errors=True)
    return run


def test_macos_update_swaps_the_bundle_from_the_disk_image(tmp_path):
    exe, calls = mac_app(tmp_path / "Applications"), []
    where = {"plat": "darwin", "exe": str(exe), "frozen": True}
    assert updates.can_update(**where) == (True, "")
    path = updates.install(info(b"disk image", "macos.dmg"), opener=serve(b"disk image"), run=fake_mac_tools(calls), **where)
    assert os.path.samefile(path, tmp_path / "Applications" / "tex2ldraw.app")
    assert exe.read_bytes() == b"new app"
    # unpacked under the app's own name in a hidden folder (macOS keeps the name it first saw)
    dest = calls[1].split(" ", 1)[1]
    assert os.path.basename(dest) == "tex2ldraw.app" and updates.STAGE in dest
    stage = tmp_path / "Applications" / updates.STAGE
    assert sorted(os.listdir(tmp_path / "Applications")) == [updates.STAGE, "tex2ldraw.app"]
    assert os.listdir(stage) == ["old"] and os.listdir(stage / "old") == ["tex2ldraw.app"]
    assert [c.split(" ")[0] for c in calls] == ["hdiutil", "ditto", "hdiutil", "xattr", updates.LSREGISTER]
    updates.cleanup(wait=0, **where).join()
    assert os.listdir(tmp_path / "Applications") == ["tex2ldraw.app"]


def test_macos_start_deletes_what_an_earlier_update_left_as_app_new(tmp_path):
    exe = mac_app(tmp_path / "Applications")
    for left in ("tex2ldraw.app.new", "tex2ldraw.app.old"):
        (tmp_path / "Applications" / left / "Contents").mkdir(parents=True)
    updates.cleanup(wait=0, plat="darwin", exe=str(exe), frozen=True).join()
    assert os.listdir(tmp_path / "Applications") == ["tex2ldraw.app"]


def test_macos_update_that_cannot_mount_changes_nothing(tmp_path):
    exe, calls = mac_app(tmp_path / "Applications"), []
    with pytest.raises(RuntimeError, match="hdiutil failed: no mountable"):
        updates.install(info(b"disk image", "macos.dmg"), opener=serve(b"disk image"),
                        run=fake_mac_tools(calls, fail="hdiutil"), plat="darwin", exe=str(exe), frozen=True)
    assert exe.read_bytes() == b"old app" and os.listdir(tmp_path / "Applications") == ["tex2ldraw.app"]


def test_macos_says_to_move_the_app_to_applications(tmp_path, monkeypatch):
    moved = mac_app(tmp_path / "private" / "AppTranslocation" / "1234" / "d")
    ok, why = updates.can_update(plat="darwin", exe=str(moved), frozen=True)
    assert not ok and "temporary copy" in why and "Applications" in why
    exe = mac_app(tmp_path / "image")
    monkeypatch.setattr(updates, "_writable", lambda folder: False)  # the mounted disk image, Downloads behind a lock
    ok, why = updates.can_update(plat="darwin", exe=str(exe), frozen=True)
    assert not ok and "Applications" in why
    with pytest.raises(updates.Refused):
        updates.install(info(b"x", "macos.dmg"), opener=serve(b"x"), plat="darwin", exe=str(exe), frozen=True)


def test_relaunch_starts_the_new_one_as_its_own_program(tmp_path, monkeypatch):
    started = []
    popen = lambda cmd, **kw: started.append((cmd, kw))
    monkeypatch.setenv("_MEIPASS2", "C:/Temp/_MEI1")
    monkeypatch.setenv("_PYI_APPLICATION_HOME_DIR", "C:/Temp/_MEI1")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/tmp/_MEI1")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/opt/lib")
    exe = str(tmp_path / "tex2ldraw.exe")
    updates.relaunch(exe, ["--review"], plat="win32", popen=popen)
    cmd, kw = started.pop()
    assert cmd == [exe, "--review"] and kw["creationflags"] and kw["cwd"] == str(tmp_path)
    assert kw["env"]["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
    assert not [k for k in kw["env"] if k.startswith(("_MEIPASS", "_PYI_"))]
    updates.relaunch(exe, [], plat="linux", popen=popen)
    cmd, kw = started.pop()
    assert cmd == [exe] and kw["start_new_session"] and kw["env"]["LD_LIBRARY_PATH"] == "/opt/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in kw["env"]
    updates.relaunch("/Applications/tex2ldraw.app", ["--review"], plat="darwin", popen=popen)
    assert started.pop()[0] == ["open", "-n", "/Applications/tex2ldraw.app", "--args", "--review"]
    updates.relaunch("/Applications/tex2ldraw.app", [], plat="darwin", popen=popen)
    assert started.pop()[0] == ["open", "-n", "/Applications/tex2ldraw.app"]


def test_a_new_version_is_taken_from_the_repo_under_either_name_only():
    f = "releases/download/v9.0.0/tex2ldraw-9.0.0-macos.dmg"
    for repo in ("tex2ldraw-releases", "tex2ldraw"):  # its name now, and the one it is to get
        assert updates.DOWNLOADS.match(f"https://github.com/fhareide/{repo}/{f}")
        assert updates.OURS.match(f"https://github.com/fhareide/{repo}/releases/tag/v9.0.0")
    for url in (f"https://github.com/fhareide/tex2ldraw-other/{f}", f"https://github.com/other/tex2ldraw/{f}",
                f"http://github.com/fhareide/tex2ldraw/{f}", f"https://github.com.example.org/fhareide/tex2ldraw/{f}",
                f"https://example.org/?https://github.com/fhareide/tex2ldraw/{f}"):
        assert not updates.OURS.match(url) and not updates.DOWNLOADS.match(url)
