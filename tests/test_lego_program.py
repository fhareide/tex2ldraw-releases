"""lego-bridge as a program of its own: answers, errors, progress and cancelling."""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error

import numpy as np
import pytest

from tex2ldraw import lego, lego_program, lego_wire as wire
from tex2ldraw.lego_model import Brick, Mesh, SheetBundle


@pytest.fixture
def ran(monkeypatch, lego_bridge):
    """The Program that lego.py asks."""
    p = lego_program.Program([*lego_bridge, "serve"])
    monkeypatch.setattr(lego, "_backend", lambda: p)
    yield p
    p.close()


def test_meshes_and_pictures_survive_the_wire():
    rng = np.random.default_rng(1)
    m = Mesh("Shell", rng.random((5, 3)) / 3, rng.random((5, 2)), np.array([[0, 1, 2], [2, 3, 4]]), rng.random((5, 2)))
    empty = Mesh("None", np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), int))

    def there_and_back(method, x):
        return wire.decode(method, json.loads(json.dumps(wire.encode(method, x))))

    def same(a, b):
        assert a.name == b.name and (a.vt1 is None) == (b.vt1 is None)
        for k in ("v", "vt", "f") + (("vt1",) if a.vt1 is not None else ()):
            x, y = getattr(a, k), getattr(b, k)
            assert x.shape == y.shape and x.dtype == y.dtype and (x == y).all()
    b = there_and_back("brick", Brick("3005", "L", [m, empty], "<x/>", {"Name": "Brick 1X1"}, b"\x89PNG\x00\xff"))
    same(b.meshes[0], m), same(b.meshes[1], empty)
    assert (b.xml, b.partinfo, b.shell_png) == ("<x/>", {"Name": "Brick 1X1"}, b"\x89PNG\x00\xff")
    assert there_and_back("brick", None) is None
    s = there_and_back("sticker_sheet", SheetBundle({"1_2": b"\x00"}, {"7": m}, {"uuid": empty}, {2: 90}))
    same(s.shapes["7"], m)
    assert s.textures == {"1_2": b"\x00"} and s.rotations == {2: 90}


@pytest.mark.parametrize("e", [LookupError("no brick 1"), ValueError("bad"), FileNotFoundError(2, "gone", "f"), TimeoutError("late"),
                               KeyError("Url"), urllib.error.URLError("no network"),
                               urllib.error.HTTPError("u", 503, "busy", None, None)])
def test_errors_come_back_as_what_callers_catch(e):
    back = wire.decode_error(json.loads(json.dumps(wire.encode_error(e))))
    assert type(back) is type(e) and str(back) == str(e)


@pytest.mark.lego
def test_an_error_from_the_program(ran, tmp_path):
    with pytest.raises(FileNotFoundError):
        lego.texture_designs(str(tmp_path / "none"))
    assert lego.brick("3005", "L", str(tmp_path / "none"), download=False) is None  # and it still answers


@pytest.mark.lego
def test_it_has_all_it_needs(lego_bridge):
    r = subprocess.run([*lego_bridge, "check"], capture_output=True)
    assert r.returncode == 0, r.stdout.decode()


@pytest.mark.lego
def test_the_check_tells_a_whole_program_from_a_broken_one(ran, monkeypatch, tmp_path):
    assert lego.check()["protocol"] == wire.PROTOCOL
    broken = tmp_path / "broken.py"
    broken.write_text('print(\'{"error": {"type": "OSError", "message": "no fmod"}}\')')
    for argv in ([sys.executable, str(broken), "serve"], [str(tmp_path / "none"), "serve"]):
        monkeypatch.setattr(lego, "_backend", lambda: lego_program.Program(argv))
        with pytest.raises(lego.Unavailable):
            lego.check()


@pytest.mark.lego
def test_requests_from_several_threads(ran):
    out = [None] * 24

    def ask(i):
        out[i] = lego.picture_url("element", str(i))
    ts = [threading.Thread(target=ask, args=(i,)) for i in range(len(out))]
    [t.start() for t in ts], [t.join(30) for t in ts]
    assert all(u.endswith(f"/{i}.jpg") for i, u in enumerate(out))


@pytest.fixture
def indexed(tmp_path):
    """Folders with the instructions of three sets without models already there: a crawl asks nobody."""
    d = [tmp_path / n for n in ("index", "sets", "models")]
    [x.mkdir() for x in d]
    for sku in ("111", "222", "333"):
        (d[1] / f"{sku}.json").write_text('{"BuildingInstructions": []}')
    return [str(x) for x in d]


@pytest.mark.lego
def test_crawl_tells_its_progress(ran, indexed):
    steps, done = [], []
    n = lego.crawl(["111", "222", "333"], *indexed, 0, (0, 0), lambda *a: steps.append(a), lambda: False, lambda: done.append(1))
    assert n == 3 and steps == [(0, 3, "111"), (1, 3, "222"), (2, 3, "333")] and len(done) == 3
    assert sorted(os.listdir(indexed[0])) == ["111.json", "222.json", "333.json"]


@pytest.mark.lego
def test_a_cancelled_crawl_stops_in_the_program(ran, indexed):
    todo = ["111", "222", "333"] * 3000
    n = lego.crawl(todo, *indexed, 0, (0, 0), None, lambda: True)
    assert n < len(todo)


@pytest.mark.lego
def test_a_callback_that_raises_stops_the_crawl(ran, indexed):
    def step(i, n, sku):
        raise InterruptedError("cancelled")
    with pytest.raises(InterruptedError):
        lego.crawl(["111", "222"], *indexed, 0, (0, 0), step)
    assert lego.available()


@pytest.mark.lego
def test_started_again_after_it_died(ran):
    assert lego.available()
    ran._proc.kill()
    ran._proc.wait()
    assert lego.picture_url("element", "5")


@pytest.mark.lego
def test_killed_while_asked(ran, indexed):
    def step(i, n, sku):
        ran._proc.kill()
    with pytest.raises(lego_program.Stopped):
        lego.crawl(["111", "222", "333"] * 3000, *indexed, 0, (0, 0), step)


def test_a_program_that_is_not_one(monkeypatch, tmp_path):
    for cmd in (f'"{sys.executable}" -c "print(1)"', str(tmp_path / "missing")):
        monkeypatch.setenv("TEX2LDRAW_LEGO_BRIDGE", cmd)
        assert not lego.available()
        with pytest.raises(lego.Unavailable):
            lego.skulist()


@pytest.mark.lego
def test_the_named_program_is_used():
    assert isinstance(lego._backend(), lego_program.Program) and lego.available()
    lego._backend().close()


def test_an_installed_program_is_found(monkeypatch, tmp_path):
    monkeypatch.setenv("TEX2LDRAW_CONFIG", str(tmp_path / "settings.json"))
    assert lego_program.installed() is None
    exe = tmp_path / "lego-bridge" / lego_program.NAME
    exe.parent.mkdir()
    exe.write_bytes(b"")
    assert lego_program.installed() == [str(exe), "serve"]


@pytest.mark.lego
def test_it_ends_with_the_program_that_started_it(lego_bridge):
    p = subprocess.Popen([*lego_bridge, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    p.stdin.write(b'{"id": 1, "method": "hello"}\nnonsense\n')
    p.stdin.flush()
    got = [json.loads(p.stdout.readline()) for _ in range(2)]
    assert {"id": 1, "result": {"protocol": wire.PROTOCOL}} in got and any("error" in g for g in got)
    p.stdin.close()
    t = time.time()
    assert p.wait(10) == 0 and time.time() - t < 10


@pytest.mark.lego
def test_one_call_from_the_command_line(lego_bridge):
    def call(*a):
        r = subprocess.run([*lego_bridge, "call", *a], capture_output=True)
        return r.returncode, json.loads(r.stdout)
    code, out = call("picture_url", '{"kind": "element", "ident": "300501"}')
    assert code == 0 and "300501" in out["result"]
    assert call("nope")[1]["error"]["type"] == "ValueError" and call("skulist", "[1]")[0] == 1
