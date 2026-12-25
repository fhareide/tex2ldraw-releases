"""The new layout's previous and next part: the page's own code, run in Node (skipped where there is none)."""
import json
import os
import re
import shutil
import subprocess

import pytest

PAGE = os.path.join(os.path.dirname(__file__), "..", "tex2ldraw", "ui", "static", "index.html")
NODE = shutil.which("node")


def step(items, key, by):
    if not NODE:
        pytest.skip("needs Node")
    with open(PAGE, encoding="utf-8") as f:
        code = re.search(r"^function nlStep\(.*?^}$", f.read(), re.M | re.S).group(0)
    done = subprocess.run([NODE, "-"], input=f"{code}\nconst to = nlStep({json.dumps(items)}, {json.dumps(key)}, {by});\nconsole.log(to ? to.key : '');",
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


ITEMS = [{"key": "a", "textures": [1], "state": "todo"}, {"key": "b", "textures": [], "state": "todo"},
         {"key": "c", "textures": [1], "state": "skipped"}, {"key": "d", "textures": [1], "state": "done"}]


def test_next_part_passes_the_ones_with_nothing_to_open():
    assert step(ITEMS, "a", 1) == "d"
    assert step(ITEMS, "d", -1) == "a"


def test_there_is_none_at_the_ends_or_with_no_part_open():
    assert step(ITEMS, "d", 1) == "" and step(ITEMS, "a", -1) == ""
    assert step(ITEMS, None, 1) == ""
