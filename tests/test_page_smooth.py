"""Smooth in the 3D view: the page's own code, run in Node (skipped where there is none)."""
import json
import os
import re
import shutil
import subprocess

import pytest

PAGE = os.path.join(os.path.dirname(__file__), "..", "tex2ldraw", "ui", "static", "index.html")
NODE = shutil.which("node")

# Two walls meeting in a 22 degree fold along x = z = 0, y 0 to 10. The right one is whole; the left one is
# cut at y = 4, as a print does. The conditional line runs the whole fold.
SETUP = """
const q = (a, b, c, d) => [a, b, c, a, c, d].flat();
const right = q([0, 0, 0], [10, 0, 4], [10, 10, 4], [0, 10, 0]);
const cut = [...q([-10, 0, 0], [0, 0, 0], [0, 4, 0], [-10, 4, 0]), ...q([-10, 4, 0], [0, 4, 0], [0, 10, 0], [-10, 10, 0])];
const pos = [...right, ...cut], cond = [0, 0, 0, 0, 10, 0, 10, 0, 4, -10, 0, 0];
const at = (N) => { const out = {}; for (let c = 0; c < pos.length / 3; c++) if (pos[c * 3] === 0) (out[pos[c * 3 + 1]] ||= []).push([0, 1, 2].map((k) => +N[c * 3 + k].toFixed(3))); return out; };
const run = (o) => at(smoothNormals(pos, { condAngle: 75, flatAngle: 3, ...o }));
console.log(JSON.stringify({ on: run({ cond }), off: run({}), hard: run({ lines: [0, 0, 0, 0, 10, 0] }) }));
"""


@pytest.mark.skipif(not NODE, reason="needs Node")
def test_shading_goes_on_across_a_fold_the_print_cuts_up():
    with open(PAGE, encoding="utf-8") as f:
        code = re.search(r"^function smoothNormals\(.*?^}$", f.read(), re.M | re.S).group(0)
    out = json.loads(subprocess.run([NODE, "-e", code + SETUP], capture_output=True, text=True, check=True).stdout)
    for y in ("0", "4", "10"):  # one normal for both walls all along the fold, also at the cut
        assert len({tuple(n) for n in out["on"][y]}) == 1, (y, out["on"][y])
    for y in ("0", "10"):  # without a conditional line the fold stays
        assert len({tuple(n) for n in out["off"][y]}) == 2 and len({tuple(n) for n in out["hard"][y]}) == 2
