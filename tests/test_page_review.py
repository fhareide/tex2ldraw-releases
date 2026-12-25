"""Review's traffic light: the page's own code, run in Node (skipped where there is none)."""
import json
import os
import re
import shutil
import subprocess

import pytest

PAGE = os.path.join(os.path.dirname(__file__), "..", "tex2ldraw", "ui", "static", "index.html")
NODE = shutil.which("node")
# A part with every check done and nothing found; each case changes what it says
SETUP = """
const REV = {};
const light = (change) => {
  REV.data = { fresh: { ok: true, changed: [] }, header: [], facts: { part: "3005pr0001", connected: false }, named: [{ name: "Red", code: 4 }],
    colours: { tracker: [{ code: 4 }] }, original: { found: true, textures: ["a.png"], color: 15, colors: [15], residual: 0.2,
      placing: { "a.png": { choice: "shell", options: [{ id: "shell", agree: 0.6 }] } } } };
  Object.assign(REV, { api: null, check: { overlaps: [], gaps: [] }, late: false, rect: { pairs: 0 }, diff: { regions: [], share: 0, compared: 900 } });
  change(REV, REV.data);
  const rows = revChecks();
  return [revAnswer(rows), Object.fromEntries(rows.map((x) => [x.name, x.state]))];
};
"""


@pytest.fixture(scope="module")
def light():
    if not NODE:
        pytest.skip("needs Node")
    with open(PAGE, encoding="utf-8") as f:
        source = f.read()
    code = [SETUP] + [re.search(rf"^const {n} = .*$", source, re.M).group(0) for n in ("REV_NO_PRINT", "REV_NO_OVERLAP")]
    code += [re.search(rf"^function {n}\(.*?^}}$", source, re.M | re.S).group(0) for n in ("revChecks", "revAnswer", "revAstray", "revMissing")]

    def light(changes):
        calls = ",".join(f"light((R, d) => {{ {c} }})" for c in changes)
        done = subprocess.run([NODE, "-"], input="\n".join(code) + f"\nconsole.log(JSON.stringify([{calls}]));",
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)
    return light


def test_the_worst_check_sets_the_light(light):
    cases = {  # what a check says: (the answer, the check, its own light)
        "": ("go", "Print", "go"),
        "R.diff = { compared: 900, regions: [1], share: 0.011 }": ("look", "Print", "look"),
        "R.diff = { compared: 900, regions: [1], share: 0.03 }": ("no", "Print", "no"),
        "R.check.overlaps = [{ depth: 0.14 }]": ("look", "Overlaps and gaps", "look"),
        "R.check.overlaps = [{ depth: 0.14 }, { depth: 0.5 }]": ("no", "Overlaps and gaps", "no"),
        "R.check.gaps = [{ width: 2 }]": ("look", "Overlaps and gaps", "look"),
        "R.rect.pairs = 261": ("look", "Quads", "look"),
        "d.header = [{ state: 'warn', text: 'x' }]": ("look", "Header", "look"),
        "d.header = [{ state: 'info', text: 'x' }]": ("go", "Header", "go"),  # no Rebrickable key: nothing wrong with the part
        "d.named = [{ name: 'Black', code: 0 }]": ("look", "Colours", "look"),
        "d.named = []": ("go", "Colours", "go"),
        "R.rect.pairs = 1; R.diff = { compared: 900, regions: [1], share: 0.039 }": ("no", "Quads", "look"),
    }
    for change, (answer, rows) in zip(cases, light(cases)):
        want, name, state = cases[change]
        assert (answer, rows[name]) == (want, state), change


def test_what_could_not_be_checked_is_never_a_go(light):
    cases = {
        "d.original.found = false; R.diff = null": "Print",
        "d.original.textures = []; R.diff = null": "Print",
        "R.diff = { error: 'x', regions: [], share: 0 }": "Print",
        "R.diff.compared = 0": "Print",
        "R.check = { error: 'x', overlaps: [], gaps: [] }": "Overlaps and gaps",
        "R.rect = { error: 'x' }": "Quads",
        "d.facts.part = ''": "Header",
        "d.fresh.ok = false": "Parts Tracker",
    }
    for change, (answer, rows) in zip(cases, light(cases)):
        assert (answer, rows[cases[change]]) == ("look", "none"), change


def test_no_light_until_every_check_is_done(light):
    red = "R.diff = { compared: 900, regions: [1], share: 0.5 }; "
    for change in ("R.check = null", "R.rect = null", "d.facts.connected = true"):
        assert light([red + change])[0][0] == "wait", change
    assert light(["R.diff = null"])[0][0] == "wait"
    # Rebrickable is slow to answer: the header goes by what is known without it
    assert light(["d.facts.connected = true; R.late = true"])[0][0] == "go"


def test_a_print_lego_s_part_is_not_in_place_for_is_neither_a_go_nor_a_no_go(light):
    differs = "R.diff = { compared: 900, regions: [1], share: 0.039 }; "
    for astray in ("d.original.residual = 1.14", "d.original.placing['a.png'].options[0].agree = 0.29"):
        for change in (differs + astray, astray):
            assert [light([change])[0][0], light([change])[0][1]["Print"]] == ["look", "look"], change
