import json
import logging
import os
import zipfile

import pytest

from tex2ldraw import config, errlog, project


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setenv("TEX2LDRAW_CONFIG", str(tmp_path / "cfg" / "settings.json"))
    monkeypatch.setattr(config, "_cache", None)
    log = logging.getLogger("tex2ldraw.errors")
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    monkeypatch.setattr(errlog, "_log", None)
    errlog._history.clear()
    yield tmp_path / "cfg" / "logs"
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()


def _raise_empty():
    next(iter([]))


def test_message_says_where_an_error_without_text_happened():
    try:
        _raise_empty()
    except StopIteration as e:
        msg = errlog.message(e)
    assert msg.startswith("StopIteration (at test_errlog.py:")
    assert msg.endswith("in _raise_empty)")
    assert errlog.message(ValueError("bad")) == "ValueError: bad"


def test_error_logs_trace_history_and_the_request(logs):
    errlog.record("POST", "/api/convert", 200, 12.3, {"image": "a.png", "surface": "torso-front"})
    body = {"jobs": [{"image": "a.png", "surface": "torso-front", "vectors": {"chains": [{"pts": [[1, 2]]}]}}],
            "upload": "x" * 5000}
    try:
        _raise_empty()
    except StopIteration as e:
        errlog.error(e, "POST", "/api/save", body)
    text = (logs / "errors.log").read_text(encoding="utf-8")
    assert "POST /api/save: StopIteration (at" in text
    assert "Traceback" in text and "_raise_empty" in text
    assert "/api/convert 200" in text and "a.png torso-front" in text
    saved = list((logs / "requests").iterdir())
    assert len(saved) == 1 and saved[0].name.endswith("api_save.json")
    kept = json.loads(saved[0].read_text(encoding="utf-8"))["body"]
    assert kept["jobs"][0]["vectors"]["chains"][0]["pts"] == [[1, 2]]  # what it takes to replay it
    assert len(kept["upload"]) < 2100  # long strings (uploaded images) are cut


def test_old_requests_are_dropped(logs, monkeypatch):
    monkeypatch.setattr(errlog, "REQUESTS_KEPT", 3)
    for i in range(5):
        errlog._save_request("POST", f"/api/x{i}", {})
    names = sorted(os.listdir(logs / "requests"))
    assert len(names) == 3 and names[-1].endswith("api_x4.json")


def test_report_zip_has_logs_project_textures_and_request(logs, tmp_path):
    p = project.Project.open(str(tmp_path / "proj"), create=True, name="")
    tex = tmp_path / "1_0_VME_11003814_LEG_Front_1.png"
    tex.write_bytes(b"png")
    errlog.client_error({"message": "boom", "stack": "at x"})
    out = errlog.report_zip(str(tmp_path / "out" / "r.zip"), p, "k1", {tex.name: str(tex), "gone.png": "nope"},
                            {"note": "saving"}, {"request.json": {"jobs": []}})
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        info = json.loads(z.read("info.json"))
    assert {"info.json", "history.json", "settings.json", "logs/errors.log", "project/project.json",
            f"textures/{tex.name}", "request.json"} <= names
    assert "textures/gone.png" not in names
    assert info["item"] == "k1" and info["note"] == "saving" and info["version"]
