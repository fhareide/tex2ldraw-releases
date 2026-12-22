"""Rebuild data/rebrickable_ldraw.json: Rebrickable's LDraw mapping for users who don't connect.

    python -m bench.make_rebrickable_dump

Needs a Rebrickable API key: the one saved in the app (Settings > Rebrickable) or
REBRICKABLE_API_KEY. Reads every part (about 60 requests, one a second) and keeps only
what tex2ldraw can't guess on its own:

- "lego": LEGO design id -> Rebrickable parts, where Rebrickable files the design under
  other numbers (and no part of that number exists), e.g. 3626 -> 3626a, 3626b, 3626c;
- "ldraw": Rebrickable part -> its LDraw parts, where those aren't just the same name.
"""
from __future__ import annotations

import json
import sys
import time

from tex2ldraw import rebrickable


def fetch_all() -> list[dict]:
    out, page = [], 1
    while True:
        data = rebrickable._request("/lego/parts/", {"page": page, "page_size": 1000, "inc_part_details": 1})
        out += data.get("results", [])
        print(f"\r{len(out):,} / {data.get('count', 0):,} parts", end="", flush=True)
        if not data.get("next"):
            print()
            return out
        page += 1


def build(parts: list[dict]) -> dict:
    nums = {p["part_num"] for p in parts}
    lego, ldraw = {}, {}
    for p in sorted(parts, key=lambda p: (len(p["part_num"]), p["part_num"])):  # plainest part first
        num, ext = p["part_num"], p.get("external_ids") or {}
        ids = [str(x) for x in ext.get("LDraw") or []]
        if ids and ids != [num]:
            ldraw[num] = ids
        for lid in ext.get("LEGO") or []:
            lid = str(lid)
            if lid != num and lid not in nums:
                lego.setdefault(lid, []).append(num)
    return {"fetched": int(time.time()), "lego": dict(sorted(lego.items())), "ldraw": dict(sorted(ldraw.items()))}


def main():
    if not rebrickable.connected():
        sys.exit("No Rebrickable key: connect in the app's Settings or set REBRICKABLE_API_KEY")
    dump = build(fetch_all())
    with open(rebrickable.BUNDLE, "w", encoding="utf-8") as f:
        json.dump(dump, f, separators=(",", ":"))
        f.write("\n")
    print(f"{len(dump['lego']):,} design ids, {len(dump['ldraw']):,} LDraw mappings -> {rebrickable.BUNDLE}")


if __name__ == "__main__":
    main()
