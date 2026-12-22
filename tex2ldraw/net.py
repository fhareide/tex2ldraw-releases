"""HTTPS for the whole program: one certificate set-up, a GET and a GET kept in a file."""
from __future__ import annotations

import os
import ssl
import time
import urllib.request

import truststore

# OpenSSL on macOS doesn't read the Keychain, and the frozen app ships no CA file.
SSL = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
HTTPS = urllib.request.HTTPSHandler(context=SSL)
opener = urllib.request.build_opener(HTTPS)


def get(url: str, timeout: float = 60) -> bytes | None:
    """The body, or None for 204 No Content (the Builder app's "not found")."""
    req = urllib.request.Request(url, headers={"User-Agent": "tex2ldraw"})
    with opener.open(req, timeout=timeout) as r:  # follows the bundle redirects
        return None if r.status == 204 else r.read()


def cached(path: str, url: str, max_age: float | None = None, since: float = 0) -> bytes | None:
    """The file at path, downloaded from url when missing, older than max_age
    seconds or older than the time stamp since."""
    if os.path.isfile(path) and (mtime := os.path.getmtime(path)) >= since and (
            max_age is None or time.time() - mtime < max_age):
        with open(path, "rb") as f:
            return f.read()
    data = get(url)
    if data is not None:
        with open(path, "wb") as f:
            f.write(data)
    return data
