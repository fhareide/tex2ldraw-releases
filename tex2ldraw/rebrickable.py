"""LDraw part numbers and part names from the Rebrickable API, for users who connect a key.

Rebrickable's parts carry `external_ids` ({"LDraw": ["3626c"], "LEGO": ["3626"], ...}),
so a LEGO design maps to its LDraw part directly instead of guessing a/b/c
suffixes in the library folder. Geometry still comes from the local library.

The key is made on rebrickable.com (Settings > API; the API cannot hand one out
for a username and password), pasted into the app once and kept in the OS
keychain (Windows Credential Manager, macOS Keychain) through `keyring`. Without
a keychain it lives in memory for this run only. REBRICKABLE_API_KEY overrides
both. Without a key nothing here touches the network: lookups answer from the
snapshot shipped in data/rebrickable_ldraw.json, and callers fall back to their
own guesses where it has nothing.

Lookups are cached in the settings folder (rebrickable/parts.json), keyed by
design number. Rebrickable allows about one request per second; going over
gets the IP banned for days, so every request waits its turn.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache

from . import config

API = "https://rebrickable.com/api/v3"
KEY_PAGE = "https://rebrickable.com/users/{user}/settings/#api"  # Settings > API, under the user's own name
API_PAGE = "https://rebrickable.com/api/"  # explains where keys are made, for when we don't know the name
PART_PAGE = "https://rebrickable.com/parts/{part}/"
SEARCH_PAGE = "https://rebrickable.com/search/?show_printed=on&search_type=part&q={q}"


def key_page(user: str = "") -> str:
    user = (user or "").strip()
    return KEY_PAGE.format(user=urllib.parse.quote(user)) if re.fullmatch(r"[\w.@+-]{1,150}", user) else API_PAGE


def part_page(part: str = "", design: str = "") -> str | None:
    """A part's page on rebrickable.com: its own when its Rebrickable number is known, else a
    search for the LEGO design number (Rebrickable may number the mould differently, 3626 -> 3626c)."""
    part, design = (part or "").strip(), (design or "").strip()
    if re.fullmatch(r"[\w.-]{1,60}", part):
        return PART_PAGE.format(part=urllib.parse.quote(part))
    if re.fullmatch(r"[\w.-]{1,60}", design):
        return SEARCH_PAGE.format(q=urllib.parse.quote(design))
    return None
SERVICE, USER = "tex2ldraw", "rebrickable"
HIT_MAX_AGE = 30 * 24 * 3600
MISS_MAX_AGE = 7 * 24 * 3600
BATCH = 100  # design numbers per part_nums request
MIN_INTERVAL = 1.1  # seconds between requests


class KeyRefused(Exception):
    """The key was refused (401/403)."""


# -- the key ---------------------------------------------------------------
_session_key: str | None = None
# What the keychain held when first asked this run (None: nothing, or access refused). macOS
# asks for the login password on every read the app isn't trusted for, so it is read only once.
_UNREAD = object()
_stored = _UNREAD
_stored_lock = threading.Lock()


def _keyring():
    try:
        import keyring
        from keyring.backends.fail import Keyring as Fail
        if isinstance(keyring.get_keyring(), Fail):
            return None
        return keyring
    except Exception:  # noqa: BLE001 - no backend on this system
        return None


def get_key() -> str | None:
    if os.environ.get("REBRICKABLE_API_KEY"):
        return os.environ["REBRICKABLE_API_KEY"]
    if _session_key:
        return _session_key
    return _stored_key()


def _stored_key() -> str | None:
    global _stored
    with _stored_lock:
        if _stored is _UNREAD:
            kr = _keyring()
            try:
                _stored = (kr.get_password(SERVICE, USER) or None) if kr is not None else None
            except Exception:  # noqa: BLE001 - a locked or broken keychain, or a refused prompt, reads as "not connected"
                _stored = None
        return _stored


def set_key(key: str) -> bool:
    """Remember the key; True when it went into the OS keychain, False when only for this run."""
    global _session_key, _stored
    kr = _keyring()
    try:
        if kr is not None:
            kr.set_password(SERVICE, USER, key)
            _session_key, _stored = None, key
            return True
    except Exception:  # noqa: BLE001
        pass
    _session_key = key
    return False


def clear_key() -> None:
    global _session_key, _stored
    _session_key, _stored = None, None
    kr = _keyring()
    if kr is not None:
        try:
            kr.delete_password(SERVICE, USER)
        except Exception:  # noqa: BLE001 - nothing stored
            pass


def connected() -> bool:
    return bool(get_key())


def status() -> dict:
    env = bool(os.environ.get("REBRICKABLE_API_KEY"))
    return {"connected": connected(), "env": env, "keychain": _keyring() is not None,
            "session_only": bool(_session_key) and not env,
            "busy": _busy.is_set(), "error": _error}


# -- HTTP ------------------------------------------------------------------
_net_lock = threading.Lock()
_last = 0.0


def _open(url: str, key: str, timeout: float) -> bytes:
    from . import net  # truststore: the OS certificate store, also in the frozen app
    req = urllib.request.Request(url, headers={"User-Agent": "tex2ldraw", "Authorization": f"key {key}",
                                               "Accept": "application/json"})
    with net.opener.open(req, timeout=timeout) as r:
        return r.read()


def _request(path: str, params: dict | None = None, key: str | None = None, timeout: float = 30):
    """JSON from the API, one request at a time and at most one a second; one retry after a 429."""
    global _last
    key = key or get_key()
    if not key:
        raise KeyRefused("not connected")
    url = f"{API}{path}" + ("?" + urllib.parse.urlencode(params) if params else "")
    with _net_lock:
        for attempt in (0, 1):
            wait = _last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            try:
                return json.loads(_open(url, key, timeout))
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    raise KeyRefused(f"Rebrickable refused the key ({e.code})") from e
                if e.code == 429 and attempt == 0:
                    m = re.search(r"(\d+) second", e.read().decode("utf-8", "replace"))
                    time.sleep(min(int(m.group(1)) if m else 5, 60) + 1)
                    continue
                raise
            finally:
                _last = time.monotonic()


def validate(key: str) -> None:
    """Raises KeyRefused when Rebrickable refuses the key, URLError when it can't be reached."""
    _request("/lego/colors/", {"page_size": 1}, key=key)


# -- part lookups ----------------------------------------------------------
_cache_lock = threading.Lock()
_parts: dict | None = None


def cache_path() -> str:
    return os.path.join(os.path.dirname(config.config_path()), "rebrickable", "parts.json")


def _load() -> dict:
    global _parts
    if _parts is None:
        try:
            with open(cache_path(), encoding="utf-8") as f:
                _parts = json.load(f)
        except (OSError, ValueError):
            _parts = {}
    return _parts


def _save() -> None:
    os.makedirs(os.path.dirname(cache_path()), exist_ok=True)
    tmp = cache_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_parts, f, separators=(",", ":"), sort_keys=True)
    os.replace(tmp, cache_path())


def _fresh(e: dict | None) -> bool:
    if not e:
        return False
    if e.get("part_num") and not e.get("ldraw") and "bricklink" not in e:
        return False  # kept by a version that didn't ask for the BrickLink numbers yet
    return time.time() - e.get("t", 0) < (HIT_MAX_AGE if e.get("part_num") else MISS_MAX_AGE)


def _entry(r: dict) -> dict:
    ext = r.get("external_ids") or {}
    return {"part_num": r.get("part_num"), "name": r.get("name") or "",
            "ldraw": [str(x) for x in ext.get("LDraw") or []],
            "bricklink": [str(x) for x in ext.get("BrickLink") or []], "t": time.time()}


def _number(design: str) -> str:
    """'11003626' (texture design ID) -> '3626'; plain numbers stay as they are."""
    return str(int(design[2:])) if re.fullmatch(r"11\d{6}", design or "") else str(design)


# -- the snapshot shipped with the program -----------------------------------
# For users who never connect: Rebrickable's mapping as of the day it was made
# (bench/make_rebrickable_dump.py). Only what can't be guessed is kept: LEGO design
# ids filed under another part number, and parts whose LDraw name differs from theirs.
BUNDLE = os.path.join(os.path.dirname(__file__), "data", "rebrickable_ldraw.json")


@lru_cache(maxsize=1)
def _bundle() -> dict:
    try:
        with open(BUNDLE, encoding="utf-8") as f:
            b = json.load(f)
        return {"lego": b.get("lego") or {}, "ldraw": b.get("ldraw") or {}, "fetched": b.get("fetched", 0)}
    except (OSError, ValueError):
        return {"lego": {}, "ldraw": {}, "fetched": 0}


def bundled(design: str) -> dict | None:
    """The snapshot's entry for a design or part number, None when the snapshot adds nothing to a guess."""
    if not design:
        return None
    b, n = _bundle(), _number(design)
    parts = b["lego"].get(n) or [n]
    if parts == [n] and n not in b["ldraw"]:
        return None
    # every variant's LDraw parts: the fit takes whichever carries the print best
    ids = list(dict.fromkeys(i for p in parts for i in b["ldraw"].get(p, [p])))
    return {"part_num": parts[0], "name": "", "ldraw": ids, "bundled": True}


def info(design: str) -> dict | None:
    """The entry for a design or part ({"part_num", "name", "ldraw"}), never the network:
    the live lookup cache when connected, else the shipped snapshot."""
    if not design:
        return None
    if connected():
        with _cache_lock:
            e = _load().get(_number(design))
        if e and e.get("part_num"):
            return e
    return bundled(design)


def library_part(part_num: str, lib: str | None = None) -> str | None:
    """The LDraw library's part for a Rebrickable part number, None when it has none.

    Connected: the LDraw ids Rebrickable lists for the part (from the cache, so prefetch
    first) that the library has. Otherwise, or when Rebrickable lists none, a part file of
    the same name (most plain moulds), then a part whose own header credits the number
    ("0 !KEYWORDS Rebrickable 973pr1234"), or its BrickLink number when it credits no
    Rebrickable one (see near_part for when it credits another). The same-name file comes first because other
    parts credit plain numbers too (15570.dat names 6141, which LDraw has as 6141.dat).
    """
    from .ldraw_lib import find_file, part_for, part_for_bricklink
    for p in (info(part_num) or {}).get("ldraw", []):
        if find_file(p + ".dat", lib):
            return p
    if re.fullmatch(r"[\w.-]+", part_num or "") and find_file(part_num + ".dat", lib):
        return part_num
    if own := part_for(part_num, lib):
        return own
    for b in (info(part_num) or {}).get("bricklink", []):
        if (hit := part_for_bricklink(b, lib)) and not hit[1]:
            return hit[0]
    return None


def near_part(part_num: str, lib: str | None = None) -> dict | None:
    """For a print library_part has nothing for: the library's part of the same BrickLink number
    that credits another Rebrickable print, {"ldraw", "bricklink", "rebrickable"}, else None. The
    lobster 27152pr0002 is BrickLink's 27152pb01, and so is 27152p01.dat, made for 27152pr0001 (#82)."""
    from .ldraw_lib import part_for_bricklink
    for b in (info(part_num) or {}).get("bricklink", []):
        if (hit := part_for_bricklink(b, lib)) and hit[1] and hit[1].lower() != part_num.lower():
            return {"ldraw": hit[0], "bricklink": b, "rebrickable": hit[1]}
    return None


def prefetch(designs, fresh: bool = False) -> int:
    """Batch-look up designs not cached yet (part_nums = design number). Returns how many were fetched.
    fresh: ask about every one again, cached or not (Rebrickable adds LDraw ids as parts come)."""
    if not connected():
        return 0
    with _cache_lock:
        todo = sorted({_number(d) for d in designs if d} - (set() if fresh else {n for n, e in _load().items() if _fresh(e)}))
    done = 0
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        data = _request("/lego/parts/", {"part_nums": ",".join(chunk), "inc_part_details": 1, "page_size": 1000})
        found = {r["part_num"]: _entry(r) for r in data.get("results", [])}
        with _cache_lock:
            parts = _load()
            for n in chunk:
                # a miss here may still be under another part_num: resolve() asks by LEGO id then
                parts[n] = found.get(n) or {"t": time.time(), "batch_miss": True}
            _save()
        done += len(chunk)
    return done


def resolve(design: str) -> dict | None:
    """Like info(), but asks Rebrickable when needed: by part number, then by LEGO design ID."""
    if not connected() or not design:
        return bundled(design)
    n = _number(design)
    with _cache_lock:
        e = _load().get(n)
    if not _fresh(e):
        prefetch([n])
        with _cache_lock:
            e = _load().get(n)
    if e and not e.get("part_num") and e.get("batch_miss"):
        data = _request("/lego/parts/", {"lego_id": n, "inc_part_details": 1})
        res = data.get("results") or []
        e = _entry(res[0]) if res else {"t": time.time()}
        if res:  # a design split into variants (3626a/b/c): the fit picks among all their LDraw parts
            e["ldraw"] = list(dict.fromkeys(i for r in res for i in _entry(r)["ldraw"]))
        with _cache_lock:
            _load()[n] = e
            _save()
    return e if e and e.get("part_num") else bundled(design)


# -- one printed part, by its link ------------------------------------------
IMAGES = "cdn.rebrickable.com"   # where the API's picture links point; nothing else is fetched
IMAGE_MAX = 20 * 1024 * 1024


def part_number(text: str) -> str:
    """The part number in a link to a part's page, or typed by itself."""
    text = (text or "").strip()
    m = re.match(r"(?:https?://)?(?:www\.)?rebrickable\.com/parts/([\w.-]+)(?:[/?#]|$)", text, re.I)
    if m:
        return m.group(1)
    if re.fullmatch(r"[\w.-]{1,60}", text) and re.search(r"\d", text):
        return text
    raise ValueError("Paste the link to a part on rebrickable.com, or its number, such as 3754pr0008")


def _get(path: str, params: dict | None = None):
    """_request with errors to show the user; None for a part Rebrickable has not."""
    try:
        return _request(path, params)
    except KeyRefused:
        raise ValueError("Rebrickable refused the key. Connect again in Settings.") from None
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise ValueError(f"Rebrickable answered {e.code}") from None
    except OSError as e:
        raise ValueError(f"Rebrickable can't be reached: {getattr(e, 'reason', e)}") from None


def image_kind(url: str) -> str:
    return "photo" if "/photos/" in url else "render" if "/ldraw/" in url else "picture"


def details(text: str) -> dict:
    """What Rebrickable knows of the part a link or number names: {part, name, print (what is on it),
    mould, ldraw: [its LDraw numbers], color, years, images: [{url, kind}], keywords}. Its photos come
    first, then LEGO's own pictures, then renders of LDraw parts."""
    if not connected():
        raise ValueError("Connect Rebrickable in Settings first: it takes a free API key")
    num = part_number(text)
    p = _get(f"/lego/parts/{urllib.parse.quote(num)}/")
    if p is None:
        raise ValueError(f"Rebrickable has no part {num}")
    colors = (_get(f"/lego/parts/{urllib.parse.quote(num)}/colors/") or {}).get("results") or []
    colors.sort(key=lambda c: -(c.get("num_sets") or 0))
    sets = []
    if colors:
        found = _get(f"/lego/parts/{urllib.parse.quote(num)}/colors/{colors[0]['color_id']}/sets/", {"page_size": 3})
        sets = [s["set_num"] for s in (found or {}).get("results") or []]
    images = []
    for url in [p.get("part_img_url"), *(c.get("part_img_url") for c in colors)]:
        if url and url not in [i["url"] for i in images]:
            images.append({"url": url, "kind": image_kind(url)})
    images.sort(key=lambda i: ["photo", "picture", "render"].index(i["kind"]))
    ext, name = p.get("external_ids") or {}, p.get("name") or ""
    m = (re.search(r"\bwith (.+?) (?:Print|Pattern)$", name)
         or re.match(r"Mini(?:fig|doll) Head,? (?!with\b)(.+?) (?:Print|Pattern)(?: \[[^\]]*\])*$", name))
    years = sorted({y for y in (p.get("year_from"), p.get("year_to")) if y})
    return {"part": p["part_num"], "name": name, "print": m.group(1) if m else "", "mould": p.get("print_of") or "",
            "ldraw": [str(x) for x in ext.get("LDraw") or []], "color": colors[0]["color_name"] if colors else "",
            "years": "-".join(map(str, years)), "images": images,
            # with more photos of it. The API names one picture per colour; Rebrickable's page can have a photo
            # besides, but is closed to programs, so the user copies it there
            "pages": [{"site": "Rebrickable", "id": p["part_num"]},
                      *({"site": s, "id": str(ext[s][0])} for s in PAGES if ext.get(s))],
            "keywords": [f"Rebrickable {p['part_num']}", *(f"BrickLink {x}" for x in (ext.get("BrickLink") or [])[:1]),
                         *(f"Set {re.sub(r'-1$', '', s)}" for s in sets)]}


PAGES = {"Rebrickable": "https://rebrickable.com/parts/", "BrickLink": "https://www.bricklink.com/v2/catalog/catalogitem.page?P=", "BrickOwl": "https://www.brickowl.com/catalog/"}


def other_page(site: str, part: str) -> str:
    """The part's page on another site, by its number there."""
    if site not in PAGES or not re.fullmatch(r"[\w.\-]{1,40}", part):
        raise ValueError("No such page")
    return PAGES[site] + part


def picture(url: str) -> bytes:
    """One of the pictures details() lists. The key is not sent with it."""
    from .net import opener
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.netloc != IMAGES:
        raise ValueError("Not a picture of Rebrickable's")
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "tex2ldraw"}), timeout=30) as r:
            data = r.read(IMAGE_MAX + 1)
    except OSError as e:
        raise ValueError(f"The picture can't be fetched: {getattr(e, 'reason', e)}") from None
    if len(data) > IMAGE_MAX:
        raise ValueError("The picture is too large")
    return data


_busy = threading.Event()
_error = ""


def prefetch_async(designs) -> None:
    """prefetch() in the background; errors (offline, refused key) just leave the old names."""
    global _error
    designs = list(designs)
    if not connected() or not designs:
        return
    _busy.set()
    _error = ""

    def run():
        global _error
        try:
            prefetch(designs)
        except Exception as e:  # noqa: BLE001
            _error = str(e)
            print(f"Rebrickable lookup failed: {e}")
        finally:
            _busy.clear()
    threading.Thread(target=run, daemon=True).start()
