"""Mirror in Vectors: the page's own code, run in Node (skipped where there is none)."""
import json
import os
import re
import shutil
import subprocess

import pytest

PAGE = os.path.join(os.path.dirname(__file__), "..", "tex2ldraw", "ui", "static", "index.html")
NODE = shutil.which("node")
FUNCTIONS = ("mirrorSelected", "mirrorAcross", "mirrorAxis", "partMiddle", "lduAxes", "linked", "constrain", "crosses",
             "vecRings", "inPoly", "areaAt", "innerArea", "copyAreas", "dupPlace", "isEnd")
CONSTS = ("EPS", "frameEdge", "ringPts", "pinKey")

# A 200 x 100 px print on a flat part whose middle (X 0) is at px 100. Areas: 0 the background.
SETUP = """
const box = {}, $ = (id) => (box[id] = box[id] || { textContent: "" });
let commits = 0;
const buildLines = () => {}, commitVectors = () => { commits++; };
const lduMapFor = (ps) => ({ m: [[0.1, 0, -10], [0, 0, 0], [0, 0.1, -5]], ms: ps.map(() => 1) });
const loop = (pts, left, right) => ({ pts: [...pts, [...pts[0]]], left, right, closed: true });
const rect = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
const VE = { f: [0, 0, 200, 100], sel: null, lines: new Set(), vec: null };
const frame = loop(rect(0, 0, 200, 100), 0, -1);
const mirror = (chains, regions, pick, dir, own) => {
  VE.vec = { chains: [frame, ...chains], regions }; VE.lines = new Set(pick);
  mirrorSelected(dir, own);
  return { chains: VE.vec.chains.map((c) => ({ ...c, pts: [...c.pts] })), like: VE.vec.like || {}, err: $("err").textContent, commits };
};
const eye = () => loop([[130, 30], [150, 26], [160, 50], [128, 48]], 1, 0), white = () => loop(rect(140, 34, 146, 40), 2, 1);
"""


def _js(source: str) -> str:
    out = [SETUP]
    for name in CONSTS:
        out.append(re.search(rf"^const {name} = .*$", source, re.M).group(0))
    for name in FUNCTIONS:
        out.append(re.search(rf"^function {name}\((?:[^\n]*}}$|.*?^}}$)", source, re.M | re.S).group(0))
    return "\n".join(out)


@pytest.fixture(scope="module")
def run():
    if not NODE:
        pytest.skip("needs Node")
    with open(PAGE, encoding="utf-8") as f:
        code = _js(f.read())

    def run(call):
        done = subprocess.run([NODE, "-"], input=f"{code}\nconsole.log(JSON.stringify({call}));",
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)
    return run


def _corners(chain, mirrored=False):
    return {(200 - x if mirrored else x, y) for x, y in chain["pts"]}


def test_one_eye_becomes_the_other_eyes_mirror_image(run):
    # only the right eye is selected: the left one takes its shape and colour (issue #72)
    other = "loop([[42, 32], [70, 30], [71, 47], [50, 55], [40, 50]], 3, 0)"
    for pick, way in (([1], "rl"), ([2], "rl")):  # the eye to copy, or the one to replace
        got = run(f"mirror([eye(), {other}], 4, {pick}, '{way}')")
        assert not got["err"] and got["commits"] == 1 and len(got["chains"]) == 3
        assert _corners(got["chains"][1]) == {(130, 30), (150, 26), (160, 50), (128, 48)}
        assert _corners(got["chains"][2]) == _corners(got["chains"][1], mirrored=True)
        assert got["chains"][2]["left"] == 3 and "3" in got["like"]
    got = run(f"mirror([eye(), {other}], 4, [1], 'lr')")  # the other way round
    assert _corners(got["chains"][1]) == {(158, 32), (130, 30), (129, 47), (150, 55), (160, 50)}


def test_an_eye_with_none_on_the_other_side_is_copied_whole(run):
    got = run("mirror([eye(), white()], 3, [1, 2], 'rl')")
    assert not got["err"] and len(got["chains"]) == 5
    eye, white, eye2, white2 = got["chains"][1:]
    assert _corners(eye2) == _corners(eye, mirrored=True) and _corners(white2) == _corners(white, mirrored=True)
    # new areas: the eye's in the background, the white's in the new eye
    assert (eye2["left"], eye2["right"]) == (3, 0) and (white2["left"], white2["right"]) == (4, 3)


def test_nothing_changes_where_the_copy_does_not_fit(run):
    line = "loop(rect(30, 10, 50, 90), 3, 0)"  # tall: no match for the eye, and in its way
    got = run(f"mirror([eye(), {line}], 4, [1], 'rl')")
    assert "in the way on the left" in got["err"] and got["commits"] == 0 and len(got["chains"]) == 3
    got = run("mirror([eye()], 2, [1], 'lr')")  # nothing on the left to copy
    assert "found no line on the left" in got["err"] and got["commits"] == 0


def test_shift_and_shapes_over_the_middle_mirror_in_themselves(run):
    got = run("mirror([eye()], 2, [1], 'lr', true)")
    xs = [x for x, _ in got["chains"][1]["pts"]]
    assert len(got["chains"]) == 2 and min(xs) == 128 and max(xs) == 160
    got = run("mirror([loop([[80, 40], [121, 42], [118, 60], [82, 58]], 1, 0)], 2, [1], 'lr')")
    assert len(got["chains"]) == 2 and _corners(got["chains"][1]) == _corners(got["chains"][1], mirrored=True)
