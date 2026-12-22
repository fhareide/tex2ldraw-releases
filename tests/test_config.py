import os

from tex2ldraw import config

old_download_dirs = config.old_download_dirs  # conftest turns it off for every other test


def _fresh(tmp_path, monkeypatch, **saved):
    monkeypatch.setenv("TEX2LDRAW_CONFIG", str(tmp_path / "cfg" / "settings.json"))
    monkeypatch.setattr(config, "_cache", None)
    if config.defaults.__name__ == "defaults":  # not this computer's own default output folder
        monkeypatch.setattr(config, "defaults", lambda d=config.defaults: {**d(), "out_dir": str(tmp_path / "default")})
    if saved:
        config.save(saved)


def test_downloads_live_beside_the_settings(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch, out_dir=str(tmp_path / "parts"))
    assert config.builder_dir() == os.path.join(str(tmp_path / "cfg"), "builder-app")
    config.save({"out_dir": str(tmp_path / "elsewhere")})  # the output folder moves, the downloads don't
    assert config.builder_dir() == os.path.join(str(tmp_path / "cfg"), "builder-app")


def test_downloads_already_in_the_output_folder_stay_there(tmp_path, monkeypatch):
    # Before 0.20.4 they were in <output folder>/builder-app: changing that folder lost them (issue #8).
    old = tmp_path / "parts"
    (old / "builder-app" / "textures").mkdir(parents=True)
    _fresh(tmp_path, monkeypatch, out_dir=str(old))
    assert config.builder_dir() == str(old / "builder-app")
    assert config.ldd_out_dir() == str(old / "ldd")
    config.save({"out_dir": str(tmp_path / "elsewhere")})
    monkeypatch.setattr(config, "_cache", None)  # and after a restart
    assert config.builder_dir() == str(old / "builder-app")


def test_downloads_found_in_the_default_output_folder(tmp_path, monkeypatch):
    # The output folder was changed before updating: the downloads are still in the default one.
    default = tmp_path / "Documents" / "tex2ldraw"
    (default / "builder-app").mkdir(parents=True)
    monkeypatch.setattr(config, "defaults", lambda d=config.defaults: {**d(), "out_dir": str(default)})
    _fresh(tmp_path, monkeypatch, out_dir=str(tmp_path / "Dropbox"))
    assert config.builder_dir() == str(default / "builder-app")


def test_downloads_from_before_are_still_read(tmp_path, monkeypatch):
    # Issue #8: the output folder was changed and more parts fetched since, so there are downloads
    # in both the new output folder (pinned) and the default one: both are listed, nothing moves.
    monkeypatch.setattr(config, "old_download_dirs", old_download_dirs)
    default = tmp_path / "Documents" / "tex2ldraw"
    (default / "builder-app" / "GeomDump" / "OBJ").mkdir(parents=True)
    (default / "builder-app" / "GeomDump" / "OBJ" / "3814.obj").write_text("o Shell\n")
    monkeypatch.setattr(config, "defaults", lambda d=config.defaults: {**d(), "out_dir": str(default)})
    new = tmp_path / "Dropbox"
    (new / "builder-app" / "textures").mkdir(parents=True)
    _fresh(tmp_path, monkeypatch, out_dir=str(new))
    assert config.builder_dir() == str(new / "builder-app")
    assert config.old_download_dirs("builder-app") == [str(default / "builder-app")]
    from tex2ldraw import builder_app, geomdump
    assert builder_app.textures_dirs() == [str(new / "builder-app" / "textures"), str(default / "builder-app" / "textures")]
    assert geomdump.obj_path("3814", str(tmp_path / "none")) == str(default / "builder-app" / "GeomDump" / "OBJ" / "3814.obj")
