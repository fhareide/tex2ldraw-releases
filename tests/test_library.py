"""The LDraw library from folders and zips: complete.zip, ldrawunf.zip, unofficial folders."""
import os
import time
import zipfile

import numpy as np
import pytest

from tex2ldraw import colors, config, library, ldraw_lib

LDCONFIG = "0 !COLOUR Black CODE 0 VALUE #1B2A34 EDGE #808080\n0 !COLOUR Red CODE 4 VALUE #B40000 EDGE #333333\n"
FILES = {
    "LDConfig.ldr": LDCONFIG,
    "parts/3001.dat": "0 Brick  2 x  4\n0 Name: 3001.dat\n\n0 !KEYWORDS Rebrickable 3001\n\n"
                      "1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\3001s01.dat\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 4-4disc.dat\n",
    "parts/s/3001s01.dat": "0 ~Brick  2 x  4 - Shell\n3 16 0 0 0 1 0 0 0 0 1\n2 24 0 0 0 1 0 0\n",
    "p/4-4disc.dat": "0 Disc 1.0\n4 16 0 0 0 1 0 0 1 0 1 0 0 1\n",
    "p/48/4-4disc.dat": "0 Hi-Res Disc 1.0\n3 16 0 0 0 1 0 0 0 0 1\n",
}
UNOFFICIAL = {
    "parts/99999.dat": "0 Brick  1 x  1 Unofficial\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\99999s01.dat\n",
    "parts/s/99999s01.dat": "0 ~Unofficial shell\n3 4 0 0 0 2 0 0 0 0 2\n",
    "parts/3001.dat": "0 Brick  2 x  4 (unofficial fix)\n3 16 0 0 0 9 0 0 0 0 9\n",
}


def make_zip(path, files, base=""):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(base + name, text)
    return str(path)


def make_dir(path, files):
    for name, text in files.items():
        p = path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return str(path)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Isolated settings: settings(ldraw_dir=..., unofficial_dir=...)."""
    monkeypatch.setenv("TEX2LDRAW_CONFIG", str(tmp_path / "cfg" / "settings.json"))
    monkeypatch.setattr(config, "_cache", None)
    monkeypatch.setattr(library, "RECHECK", 0.0)
    library.reset()
    ldraw_lib._local.cache_clear()
    yield lambda **kw: config.save(kw)
    library.reset()
    ldraw_lib._local.cache_clear()


def test_complete_zip_reads_like_the_folder(tmp_path, settings):
    folder = make_dir(tmp_path / "LDraw", FILES)
    zipped = make_zip(tmp_path / "complete.zip", FILES, "ldraw/")
    assert library.zip_base(zipped) == "ldraw/"
    flats = [ldraw_lib.flatten_part("3001.dat", lib) for lib in (folder, zipped)]
    assert len(flats[0].tris) == 3 and len(flats[0].lines) == 1
    np.testing.assert_allclose(flats[0].tris, flats[1].tris)
    path = ldraw_lib.find_file("48\\4-4disc.dat", zipped)
    assert path == os.path.join(zipped, "ldraw", "p", "48", "4-4disc.dat")
    assert library.first_line(path) == "0 Hi-Res Disc 1.0"
    settings(ldraw_dir=zipped)
    assert library.ok() and config.check()["ldraw_ok"]
    assert set(colors.load_ldconfig()) == {0, 4}
    assert ldraw_lib.part_for("3001") == "3001"


def test_zip_lookups_ignore_case(tmp_path, settings):
    zipped = make_zip(tmp_path / "complete.zip", {"LDConfig.ldr": LDCONFIG, "parts/3001.dat": FILES["parts/3001.dat"],
                                                  "parts/S/3001S01.DAT": FILES["parts/s/3001s01.dat"]}, "ldraw/")
    assert ldraw_lib.find_file("S\\3001s01.dat", zipped) is not None
    assert ldraw_lib.find_file("3001.DAT", zipped) is not None


def test_a_folder_holding_only_complete_zip_uses_it(tmp_path, settings):
    make_zip(tmp_path / "complete.zip", FILES, "ldraw/")
    settings(ldraw_dir=str(tmp_path))
    assert library.ok()
    assert library.sources()[0].is_zip


def test_unofficial_zip_setting(tmp_path, settings):
    lib = make_dir(tmp_path / "LDraw", FILES)
    unof = make_zip(tmp_path / "ldrawunf.zip", UNOFFICIAL)
    assert library.zip_base(unof) == ""
    settings(ldraw_dir=lib)
    assert ldraw_lib.find_file("99999.dat") is None
    settings(ldraw_dir=lib, unofficial_dir=unof)
    flat = ldraw_lib.flatten_part("99999.dat")
    assert len(flat.tris) == 1 and flat.tri_colors.tolist() == [4]
    # the official file wins over the unofficial one of the same name
    assert ldraw_lib.find_file("3001.dat") == os.path.join(lib, "parts", "3001.dat")
    names = {n for n, _t, _rb in ldraw_lib._part_index(lib)}
    assert {"3001", "99999"} <= names
    assert ldraw_lib.search_parts("unofficial") == [("99999", "Brick 1 x 1 Unofficial")]
    check = config.check()
    # with the zip's date: an old one misses parts submitted since
    day = time.strftime("%d %b %Y", time.localtime(os.path.getmtime(unof)))
    assert check["unofficial_ok"] and f"2 unofficial parts (ldrawunf.zip, {day})" == check["unofficial_msg"]


def test_unofficial_folder_setting(tmp_path, settings):
    lib = make_zip(tmp_path / "complete.zip", FILES, "ldraw/")
    unof = make_dir(tmp_path / "unof", UNOFFICIAL)
    settings(ldraw_dir=lib, unofficial_dir=unof)
    assert ldraw_lib.find_file("99999.dat") == os.path.join(unof, "parts", "99999.dat")


def test_unofficial_found_without_a_setting(tmp_path, settings):
    # LDraw's own "unofficial" folder in the library folder
    lib = make_dir(tmp_path / "a", FILES)
    make_dir(tmp_path / "a" / "unofficial", UNOFFICIAL)
    settings(ldraw_dir=lib)
    assert ldraw_lib.find_file("99999.dat") is not None
    # ... and in complete.zip
    zipped = make_zip(tmp_path / "b.zip", {**FILES, **{"unofficial/" + k: v for k, v in UNOFFICIAL.items()}}, "ldraw/")
    assert library.zip_base(zipped) == "ldraw/"
    settings(ldraw_dir=zipped)
    assert ldraw_lib.find_file("99999.dat") == os.path.join(zipped, "ldraw", "unofficial", "parts", "99999.dat")
    # ldrawunf.zip next to complete.zip
    (tmp_path / "c").mkdir()
    zipped = make_zip(tmp_path / "c" / "complete.zip", FILES, "ldraw/")
    make_zip(tmp_path / "c" / "ldrawunf.zip", UNOFFICIAL)
    settings(ldraw_dir=zipped)
    assert ldraw_lib.find_file("99999.dat") is not None


def test_a_bad_unofficial_setting_says_so(tmp_path, settings):
    settings(ldraw_dir=make_dir(tmp_path / "LDraw", FILES), unofficial_dir=str(tmp_path / "nowhere"))
    check = config.check()
    assert check["unofficial_bad"] and not check["unofficial_ok"]


def test_the_unofficial_setting_only_goes_with_its_library(tmp_path, settings):
    lib = make_dir(tmp_path / "LDraw", FILES)
    other = make_dir(tmp_path / "other", FILES)
    settings(ldraw_dir=lib, unofficial_dir=make_zip(tmp_path / "ldrawunf.zip", UNOFFICIAL))
    assert ldraw_lib.find_file("99999.dat") is not None
    assert ldraw_lib.find_file("99999.dat", other) is None


def test_a_replaced_zip_is_read_again(tmp_path, settings):
    zipped = tmp_path / "complete.zip"
    make_zip(zipped, FILES, "ldraw/")
    settings(ldraw_dir=str(zipped))
    assert ldraw_lib.find_file("99999.dat") is None
    make_zip(zipped, {**FILES, "parts/99999.dat": UNOFFICIAL["parts/99999.dat"]}, "ldraw/")
    os.utime(zipped, (1, 1))  # a new download: another time and size
    assert ldraw_lib.find_file("99999.dat") is not None


def test_a_written_part_only_uses_official_primitives(tmp_path, settings):
    from tex2ldraw import prims
    lib = make_dir(tmp_path / "LDraw", {k: v for k, v in FILES.items() if not k.startswith("p/48")})
    make_dir(tmp_path / "LDraw" / "unofficial", {"p/48/4-4disc.dat": FILES["p/48/4-4disc.dat"]})
    prims._available.cache_clear()
    assert prims._available(lib)[48] == frozenset() and prims._available(lib)[16] == {0}


def test_a_newer_unofficial_zip_in_the_same_place_brings_its_parts(tmp_path, settings):
    """A part submitted to the Parts Tracker since: found by its Rebrickable keyword once the new
    ldrawunf.zip replaces the old one (Settings, Download latest), without reading the rest again."""
    lib = make_dir(tmp_path / "LDraw", FILES)
    unof = make_zip(tmp_path / "ldrawunf.zip", UNOFFICIAL)
    settings(ldraw_dir=lib, unofficial_dir=unof)
    assert ldraw_lib.part_for("3001") == "3001" and ldraw_lib.part_for("973c01h01pr4770") is None
    read = ldraw_lib._source_index.cache_info().misses
    library.close_zip(unof)
    make_zip(unof, {**UNOFFICIAL, "parts/973p6q.dat": "0 Minifig Torso with Windsurf Pattern\n0 Name: 973p6q.dat\n\n"
                                                      "0 !KEYWORDS Rebrickable 973c01h01pr4770\n\n3 16 0 0 0 1 0 0 0 0 1\n"})
    os.utime(unof, (time.time() + 60, time.time() + 60))  # the same second as the old one would not show
    ldraw_lib.forget()
    assert ldraw_lib.part_for("973c01h01pr4770") == "973p6q"
    assert ldraw_lib._source_index.cache_info().misses == read + 1  # only the zip was read again


def test_the_downloaded_zip_is_searched_after_the_users_own(tmp_path, settings):
    """Settings' Download latest keeps ldrawunf.zip next to the settings: searched without
    changing the settings, after the user's own unofficial parts, which win."""
    lib = make_dir(tmp_path / "LDraw", FILES)
    mine = make_dir(tmp_path / "mine", {"parts/99999.dat": "0 My own 99999\n3 16 0 0 0 1 0 0 0 0 1\n"})
    settings(ldraw_dir=lib, unofficial_dir=mine)
    assert library.downloaded() == str(tmp_path / "cfg" / "ldrawunf.zip")
    assert ldraw_lib.find_file(r"s\99999s01.dat") is None
    make_zip(library.downloaded(), UNOFFICIAL)
    assert ldraw_lib.find_file(r"s\99999s01.dat") is not None
    assert ldraw_lib.find_file("99999.dat") == os.path.join(mine, "parts", "99999.dat")
    assert config.get("unofficial_dir") == mine
    msg = config.check()["unofficial_msg"]
    assert msg.startswith("2 unofficial parts (mine; downloaded ldrawunf.zip, ")


def test_the_downloaded_zip_named_in_the_setting_counts_once(tmp_path, settings):
    lib = make_dir(tmp_path / "LDraw", FILES)
    settings(ldraw_dir=lib)
    make_zip(library.downloaded(), UNOFFICIAL)
    settings(ldraw_dir=lib, unofficial_dir=library.downloaded())
    assert sum(s.unofficial for s in library.sources()) == 1


def test_the_downloaded_zip_only_goes_with_the_configured_library(tmp_path, settings):
    settings(ldraw_dir=make_dir(tmp_path / "LDraw", FILES))
    make_zip(library.downloaded(), UNOFFICIAL)
    assert ldraw_lib.find_file("99999.dat", make_dir(tmp_path / "other", FILES)) is None
