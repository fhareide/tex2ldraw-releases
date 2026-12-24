"""Rebrickable lookups, offline: key handling, batching, cache, 429 retry, and the fitting preference."""
import io
import json
import time
import urllib.error

import pytest

from tex2ldraw import autoparts, rebrickable


@pytest.fixture
def rb(tmp_path, monkeypatch):
    """A connected module with a fake API: requests are recorded, answers come from `parts`."""
    monkeypatch.setenv("TEX2LDRAW_CONFIG", str(tmp_path / "cfg" / "settings.json"))
    monkeypatch.setenv("REBRICKABLE_API_KEY", "k" * 32)
    monkeypatch.setattr(rebrickable, "_parts", None)
    monkeypatch.setattr(rebrickable, "MIN_INTERVAL", 0)
    calls = []
    parts = {"3626": {"part_num": "3626", "name": "Minifig Head", "external_ids": {"LDraw": ["3626c"]}}}
    by_lego = {"3814": {"part_num": "973", "name": "Torso", "external_ids": {"LDraw": ["973"], "LEGO": ["3814"]}}}

    def fake_open(url, key, timeout):
        calls.append(url)
        q = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
        if "part_nums" in q:
            res = [parts[n] for n in q["part_nums"].split("%2C") if n in parts]
        elif "lego_id" in q:
            res = [by_lego[q["lego_id"]]] if q["lego_id"] in by_lego else []
        else:
            res = []
        return json.dumps({"count": len(res), "results": res}).encode()
    monkeypatch.setattr(rebrickable, "_open", fake_open)
    rebrickable.calls = calls
    return rebrickable


def test_batch_lookup_reads_ldraw_ids_and_caches(rb):
    assert rb.prefetch(["11003626", "11003814"]) == 2
    assert len(rb.calls) == 1 and "part_nums=3626%2C3814" in rb.calls[0]
    assert rb.info("11003626") == {"part_num": "3626", "name": "Minifig Head", "ldraw": ["3626c"], "bricklink": [],
                                   "t": pytest.approx(time.time(), abs=60)}
    assert rb.info("11003814") is None  # a batch miss, not looked up by LEGO id yet
    rb.prefetch(["11003626"])
    assert len(rb.calls) == 1  # cached
    with open(rb.cache_path(), encoding="utf-8") as f:
        assert json.load(f)["3626"]["ldraw"] == ["3626c"]


def test_resolve_falls_back_to_lego_id(rb):
    e = rb.resolve("11003814")
    assert e["part_num"] == "973" and e["ldraw"] == ["973"]
    assert any("lego_id=3814" in u for u in rb.calls)
    n = len(rb.calls)
    assert rb.resolve("11003814")["part_num"] == "973" and len(rb.calls) == n


def test_expired_entries_are_fetched_again(rb):
    rb.prefetch(["3626"])
    rb._parts["3626"]["t"] -= rb.HIT_MAX_AGE + 1
    rb.prefetch(["3626"])
    assert len(rb.calls) == 2


def test_fresh_asks_again_though_cached(rb):
    rb.prefetch(["3626"])
    assert rb.prefetch(["3626"], fresh=True) == 1 and len(rb.calls) == 2


def test_no_key_means_no_network_and_no_data(rb, monkeypatch):
    rb.prefetch(["3626"])
    monkeypatch.delenv("REBRICKABLE_API_KEY")
    monkeypatch.setattr(rb, "_keyring", lambda: None)
    monkeypatch.setattr(rb, "_session_key", None)
    monkeypatch.setattr(rb, "_stored", rb._UNREAD)
    n = len(rb.calls)
    assert rb.prefetch(["3005"]) == 0 and rb.resolve("3005") is None
    assert rb.info("3626") is None  # disconnected: back to the bundled data
    assert len(rb.calls) == n


def test_429_waits_and_retries_once(rb, monkeypatch):
    real, tries = rb._open, []

    def throttled(url, key, timeout):
        tries.append(url)
        if len(tries) == 1:
            raise urllib.error.HTTPError(url, 429, "throttled", {}, io.BytesIO(b'{"detail": "Expected available in 0 seconds."}'))
        return real(url, key, timeout)
    monkeypatch.setattr(rb, "_open", throttled)
    monkeypatch.setattr(rb.time, "sleep", lambda s: None)
    rb.prefetch(["3626"])
    assert len(tries) == 2 and rb.info("3626")["name"] == "Minifig Head"


def test_refused_key(rb, monkeypatch):
    def refuse(url, key, timeout):
        raise urllib.error.HTTPError(url, 401, "no", {}, io.BytesIO(b"{}"))
    monkeypatch.setattr(rb, "_open", refuse)
    with pytest.raises(rb.KeyRefused):
        rb.validate("x" * 32)


def test_session_only_key_without_keychain(monkeypatch):
    monkeypatch.delenv("REBRICKABLE_API_KEY", raising=False)
    monkeypatch.setattr(rebrickable, "_keyring", lambda: None)
    monkeypatch.setattr(rebrickable, "_session_key", None)
    assert rebrickable.set_key("a" * 32) is False
    assert rebrickable.get_key() == "a" * 32 and rebrickable.status()["session_only"]
    rebrickable.clear_key()
    assert not rebrickable.connected()


def test_fit_part_prefers_rebrickable_ldraw_then_guesses(monkeypatch):
    tried = []

    def fake_best(spec, cands, root, min_cover=autoparts.MIN_COVER):
        tried.append(list(cands))
        hit = next((c for c in cands if c in fits), None)
        return ((autoparts.PartSpec(spec.design, spec.kind, hit, spec.title, spec.faces), {}) if hit else None,
                [{"part": c} for c in cands])
    monkeypatch.setattr(autoparts, "_fit_best", fake_best)
    monkeypatch.setattr(autoparts, "ldraw_candidates", lambda *s: ["3626", "3626c"])
    # Rebrickable's part takes the print: the guesses are never tried
    fits = {"3626c"}
    spec, entry = autoparts.fit_part("11003626", "3626", (), "Head", "root", prefer=("3626c",))
    assert spec.part == "3626c" and tried == [["3626c"]] and "Rebrickable" in entry["fit"]["reason"]
    # it doesn't: the guessed candidates are tried next, without repeating it
    tried.clear()
    fits = {"3626"}
    spec, _ = autoparts.fit_part("11003626", "3626", (), "Head", "root", prefer=("3626b",))
    assert spec.part == "3626" and tried == [["3626b"], ["3626", "3626c"]]


def test_key_page_link():
    assert rebrickable.key_page("fhareide") == "https://rebrickable.com/users/fhareide/settings/#api"
    assert rebrickable.key_page("") == rebrickable.key_page("../x") == rebrickable.API_PAGE


def test_library_part_prefers_rebrickable_then_keywords(rb, monkeypatch):
    from tex2ldraw import ldraw_lib
    monkeypatch.setattr(ldraw_lib, "find_file",
                        lambda name, lib=None, extra_dirs=(): name in ("3626c.dat", "6141.dat") or None)
    monkeypatch.setattr(ldraw_lib, "part_for", lambda number, lib=None: {"973pr1": "973p01", "6141": "15570"}.get(number))
    rb.prefetch(["3626"])
    assert rb.library_part("3626") == "3626c"  # Rebrickable's LDraw id, found in the library
    assert rb.library_part("973pr1") == "973p01"  # not on Rebrickable: the library's own keyword line
    assert rb.library_part("6141") == "6141"  # its own file beats another part's keyword line
    assert rb.library_part("3005") is None


def test_a_print_is_found_by_its_bricklink_number(rb, tmp_path, monkeypatch):
    """LDraw's part of the same BrickLink number: the print itself when the file credits no
    Rebrickable number, only pointed out when it credits another one (#82)."""
    from tex2ldraw import builder_app, config, ldraw_lib
    from tex2ldraw.ui.server import App
    (tmp_path / "ldraw" / "parts").mkdir(parents=True)
    for name, title, words in (("27152p01", "Animal Lobster with Eyes Pattern", "BrickLink 27152pb01, Rebrickable 27152pr0001"),
                               ("18905p03", "Crocodile Head with Yellow Eye Pattern", "Bricklink 18905pb03, set 60302"),
                               ("3010p99", "~Moved to 3010p98", "BrickLink 3010pb99"),
                               ("3010c01", "Brick with Something", "BrickLink 3010")):
        (tmp_path / "ldraw" / "parts" / f"{name}.dat").write_text(
            f"0 {title}\n0 Name: {name}.dat\n\n0 !KEYWORDS {words}\n\n4 16 0 0 0 1 0 0 1 0 1 0 0 1\n", encoding="utf-8")
    monkeypatch.setattr(config, "ldraw_dir", lambda: str(tmp_path / "ldraw"))
    numbers = {"27152pr0001": "27152pb01", "27152pr0002": "27152pb01", "18905pr0003": "18905pb03", "3010pr99": "3010pb99",
               "3010": "3010", "973pr1": "973pb1"}
    monkeypatch.setattr(rb, "_request", lambda path, params: {"results": [
        {"part_num": p, "name": p, "external_ids": {"BrickLink": [b]}} for p, b in numbers.items()]})
    rb.prefetch(numbers)
    assert {p: rb.library_part(p) for p in numbers} == {
        "27152pr0001": "27152p01", "27152pr0002": None, "18905pr0003": "18905p03", "3010pr99": None, "3010": None, "973pr1": None}
    near = {"ldraw": "27152p01", "bricklink": "27152pb01", "rebrickable": "27152pr0001"}
    assert {p: n for p in numbers if (n := rb.near_part(p))} == {"27152pr0002": near}
    monkeypatch.setattr(builder_app, "ldraw_parts", lambda: {"27152pr0002": "", "27152pr0001": "27152p01"})
    monkeypatch.setattr(builder_app, "remember_ldraw", lambda found: None)
    assert App.api_builder_ldraw({"parts": ["27152pr0001", "27152pr0002"]}) == {
        "27152pr0001": "27152p01", "27152pr0002": "", "near": {"27152pr0002": near}}
    assert App._with_ldraw([{"part": "27152pr0002"}, {"part": "27152pr0001"}]) == [
        {"part": "27152pr0002", "ldraw": "", "near": near}, {"part": "27152pr0001", "ldraw": "27152p01"}]


def test_a_part_kept_without_its_bricklink_numbers_is_asked_about_again(rb):
    rb.prefetch(["3626", "3814"])
    n = len(rb.calls)
    del rb._parts["3626"]["bricklink"]  # as an older version kept it
    rb.prefetch(["3626"])
    assert len(rb.calls) == n  # LDraw has it: nothing to look for
    rb._parts["3626"]["ldraw"] = []
    rb.prefetch(["3626"])
    assert len(rb.calls) == n + 1 and rb.info("3626")["bricklink"] == []


def test_snapshot_answers_when_not_connected(tmp_path, monkeypatch):
    from bench.make_rebrickable_dump import build
    dump = build([{"part_num": "3626c", "external_ids": {"LDraw": ["3626c"], "LEGO": ["3626"]}},
                  {"part_num": "3626b", "external_ids": {"LDraw": ["3626b"], "LEGO": ["3626"]}},
                  {"part_num": "973pr1", "external_ids": {"LDraw": ["973p01"], "LEGO": ["76382"]}},
                  {"part_num": "3001", "external_ids": {"LDraw": ["3001"], "LEGO": ["3001"]}}])
    assert dump["lego"] == {"3626": ["3626b", "3626c"], "76382": ["973pr1"]} and dump["ldraw"] == {"973pr1": ["973p01"]}
    path = tmp_path / "rb.json"
    path.write_text(json.dumps(dump))
    monkeypatch.setattr(rebrickable, "BUNDLE", str(path))
    rebrickable._bundle.cache_clear()
    assert rebrickable.resolve("11003626")["ldraw"] == ["3626b", "3626c"]  # filed under other numbers
    assert rebrickable.info("973pr1")["ldraw"] == ["973p01"]
    assert rebrickable.info("3001") is None  # nothing the guess doesn't already know


def test_keychain_is_read_once_per_run(monkeypatch):
    """macOS asks for the login password on each read, so the key is read once and remembered."""
    reads = []

    class FakeKeyring:
        def get_password(self, service, user):
            reads.append(user)
            return "k" * 32

        def set_password(self, service, user, key):
            pass

        def delete_password(self, service, user):
            pass
    monkeypatch.setattr(rebrickable, "_keyring", lambda: FakeKeyring())
    assert rebrickable.get_key() == "k" * 32
    assert rebrickable.connected() and rebrickable.status()["connected"]
    assert len(reads) == 1
    rebrickable.clear_key()
    assert not rebrickable.connected() and len(reads) == 1
    assert rebrickable.set_key("n" * 32) and rebrickable.get_key() == "n" * 32 and len(reads) == 1


def test_part_page_opens_the_print_else_searches_the_mould():
    assert rebrickable.part_page("3070bpr0199") == "https://rebrickable.com/parts/3070bpr0199/"
    assert rebrickable.part_page("", "3626").endswith("search_type=part&q=3626")
    assert rebrickable.part_page("../x y", "") is None


def test_texture_design_opens_as_its_mould():
    from tex2ldraw.ui.server import _mould_of
    assert _mould_of("11003626") == "3626" and _mould_of("11098138") == "98138"
    assert _mould_of("3626") == "3626"


def test_a_mould_with_another_number_than_its_texture_opens_its_print(monkeypatch):
    """The helmet 42861's textures are of design 208696, which is no part anywhere (issue #67)."""
    from types import SimpleNamespace as NS
    from tex2ldraw import builder_app
    from tex2ldraw.ui.server import App, _mould_of
    tex = "1003652_0_VME_11208696_3DP_Paint_1"
    el = NS(el=NS(element="6252233", decoration="1003652", parts=[NS(design="42861", decoration=[(tex, "A", "")])]))
    monkeypatch.setattr(builder_app, "_by_mould", lambda stamp: ({"6252233": el}, {"42861": [el]}))
    monkeypatch.setattr(builder_app, "_index_stamp", lambda: ("issue 67",))
    monkeypatch.setattr(builder_app, "catalog", lambda: NS(elements={"6252233": {"part": "42861pat0001pr0001"}}))
    for design in ("11208696", "11208696-reve"):
        look = App.api_rebrickable_open({"design": design, "decoration": "1003652", "look": True})
        assert look == {"part": "42861pat0001pr0001", "mould": "42861"}
    assert _mould_of("11003626") == "3626"  # not in the index: its own number, as ever
