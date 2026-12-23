"""Every test runs as a user who never connected Rebrickable and has no shipped snapshot,
whatever key this computer's keychain holds; tests of those set them up themselves."""
import os
import tempfile

import pytest

# no test reads or moves the parts in this computer's own Documents folder
os.environ["TEX2LDRAW_WORK"] = os.path.join(tempfile.gettempdir(), "tex2ldraw-tests-work")

from tex2ldraw import config, lego_program, rebrickable

# The lego-bridge program is not part of this repo. Tests marked "lego" use a built one, the one named here
# or the one packaging/get_lego_bridge.py fetched, and are skipped without it.
NAME = "lego-bridge.exe" if os.name == "nt" else "lego-bridge"
BRIDGE = os.path.abspath(os.environ.get("LEGO_BRIDGE_TESTED") or os.path.join(
    os.path.dirname(__file__), "..", "packaging", "build", "lego-bridge", NAME))


def pytest_configure(config):
    config.addinivalue_line("markers", "lego: needs the lego-bridge program")


def pytest_collection_modifyitems(items):
    if not os.path.isfile(BRIDGE):
        for i in items:
            if i.get_closest_marker("lego"):
                i.add_marker(pytest.mark.skip(reason="needs the lego-bridge program"))


@pytest.fixture(autouse=True)
def lego_bridge(request, monkeypatch):
    """No test asks LEGO's side unless it is marked: the command of the program, or None."""
    marked = request.node.get_closest_marker("lego")
    monkeypatch.setattr(lego_program, "FETCHED", "")
    monkeypatch.setenv("TEX2LDRAW_LEGO_BRIDGE", f'"{BRIDGE}"' if marked else "")
    return [BRIDGE] if marked else None


@pytest.fixture(autouse=True)
def no_rebrickable(tmp_path, monkeypatch):
    monkeypatch.delenv("REBRICKABLE_API_KEY", raising=False)
    monkeypatch.setattr(rebrickable, "_keyring", lambda: None)
    monkeypatch.setattr(rebrickable, "_session_key", None)
    monkeypatch.setattr(rebrickable, "_stored", rebrickable._UNREAD)
    monkeypatch.setattr(rebrickable, "_parts", None)
    monkeypatch.setattr(rebrickable, "BUNDLE", str(tmp_path / "no-snapshot.json"))
    rebrickable._bundle.cache_clear()
    # this computer's downloads from before 0.20.4 stay out of the tests (test_config tests them)
    monkeypatch.setattr(config, "old_download_dirs", lambda sub: [])
    yield
    rebrickable._bundle.cache_clear()
