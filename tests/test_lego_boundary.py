"""LEGO's Builder app is reached through lego.py and the lego-bridge program only; without it the app runs."""
import os
import subprocess
import sys

import pytest

import tex2ldraw
from tex2ldraw import builder_app, lego

ROOT = os.path.dirname(tex2ldraw.__file__)


@pytest.fixture
def no_bridge(monkeypatch, tmp_path):
    monkeypatch.setenv("TEX2LDRAW_CONFIG", str(tmp_path / "settings" / "settings.json"))  # no program installed there


def test_without_the_bridge_questions_say_so(no_bridge, tmp_path, monkeypatch):
    monkeypatch.setattr(builder_app, "root", lambda: str(tmp_path))
    assert not lego.available()
    with pytest.raises(lego.Unavailable):
        builder_app.import_brick("3001", "A")
    assert builder_app.texture_designs() == {} and builder_app.texture_materials() == {}
    monkeypatch.setattr(builder_app, "SETS_DATA", str(tmp_path / "none.json"))
    monkeypatch.setattr(builder_app, "PARTS_DATA", str(tmp_path / "none.json.gz"))
    assert builder_app.skus() == [] and builder_app.indexed_skus() == set()


def test_the_app_starts_without_the_bridge(tmp_path):
    code = ("import tex2ldraw.ui.server, tex2ldraw.cli, tex2ldraw.batch, tex2ldraw.review, tex2ldraw.cli_tool\n"
            "from tex2ldraw import lego, lego_program; lego_program.FETCHED = ''; assert not lego.available()\n")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=os.path.dirname(ROOT),
                   env={**os.environ, "TEX2LDRAW_LEGO_BRIDGE": "", "TEX2LDRAW_CONFIG": str(tmp_path / "settings.json")})
