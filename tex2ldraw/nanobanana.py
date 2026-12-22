"""A straightened photo cleaned up by Google's Nano Banana, for users who add a Gemini API key.

Without a key nothing here touches the network: the page then gives the picture and the prompt to use in
the Gemini app by hand. With one, a picture is sent only when the user presses the button for it, once
per press (never tried again by itself, as each picture made is charged to the key's owner).

The key is made in Google AI Studio and kept as Rebrickable's is (rebrickable.py): in the system's
keychain, or for this run only without one. GEMINI_API_KEY overrides it.
"""
from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"
KEY_PAGE = "https://aistudio.google.com/apikey"
MODEL = "gemini-nano-banana-3"
SIZE, PRICE = "2K", "$0.05"   # Google's price for one picture of this size, 2026-12; shown on the button
TIMEOUT = 240
SERVICE, USER = "tex2ldraw", "gemini"

_UNREAD = object()
_key = _UNREAD            # what the keychain held when first asked, or the key given since
_session_only = False
_lock = threading.Lock()


def _keyring():
    from .rebrickable import _keyring as find
    return find()


def get_key() -> str | None:
    global _key
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    with _lock:
        if _key is _UNREAD:
            kr = _keyring()
            try:
                _key = (kr.get_password(SERVICE, USER) or None) if kr is not None else None
            except Exception:  # noqa: BLE001 - a locked keychain or a refused prompt reads as no key
                _key = None
        return _key


def set_key(key: str) -> None:
    global _key, _session_only
    kr, _session_only = _keyring(), True
    if kr is not None:
        try:
            kr.set_password(SERVICE, USER, key)
            _session_only = False
        except Exception:  # noqa: BLE001 - kept for this run
            pass
    _key = key


def clear_key() -> None:
    global _key, _session_only
    _key, _session_only = None, False
    kr = _keyring()
    if kr is not None:
        try:
            kr.delete_password(SERVICE, USER)
        except Exception:  # noqa: BLE001 - nothing stored
            pass


def status() -> dict:
    return {"connected": bool(get_key()), "env": bool(os.environ.get("GEMINI_API_KEY")),
            "session_only": _session_only, "price": PRICE}


def _call(path: str, key: str, body: dict | None = None, timeout: float = 30) -> dict:
    from .net import opener  # the system's certificates, also in the packaged app
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json", "User-Agent": "tex2ldraw"})
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ValueError(_refusal(e.code, e.read())) from None
    except TimeoutError:
        raise ValueError("Google took too long to answer. The picture may still have been charged.") from None
    except OSError as e:
        raise ValueError(f"Google can't be reached: {getattr(e, 'reason', e)}") from None


def _refusal(code: int, raw: bytes) -> str:
    try:
        j = json.loads(raw)
        err = (j[0] if isinstance(j, list) else j)["error"]
        said = str(err.get("message") or "").strip()
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        said = ""
    if code in (401, 403) or "API key" in said:
        return f"Google refused the key: {said or code}"
    if code == 429:
        return f"Google's limit for this key is reached, or it has no billing set up, which pictures need: {said or code}"
    return f"Google answered {code}: {said or 'no reason given'}"


def validate(key: str) -> None:
    """ValueError when Google refuses the key. Lists models, which costs nothing."""
    _call("/models?pageSize=1", key)


def clean(png_base64: str, prompt: str, ratio: str) -> str:
    """The picture (base64 PNG) redrawn by the prompt, as base64."""
    key = get_key()
    if not key:
        raise ValueError("Add a Gemini API key first")
    j = _call("/interactions", key, {
        "model": MODEL,
        "input": [{"type": "text", "text": prompt}, {"type": "image", "mime_type": "image/png", "data": png_base64}],
        "response_format": {"type": "image", "mime_type": "image/png", "aspect_ratio": ratio, "image_size": SIZE},
    }, TIMEOUT)
    for step in reversed(j.get("steps") or []):   # the last one is the answer, earlier ones its drafts
        if step.get("type") == "model_output":
            for item in reversed(step.get("content") or []):
                if item.get("type") == "image" and item.get("data"):
                    return item["data"]
    if (j.get("output_image") or {}).get("data"):
        return j["output_image"]["data"]
    said = " ".join(str(j.get("output_text") or "").split())[:300]
    raise ValueError("Nano Banana made no picture" + (f". It said: {said}" if said else ""))
