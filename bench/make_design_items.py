"""Rebuild data/design_items.json: texture design ID -> original geom OBJ items and a name.

    python -m bench.make_design_items [--sorted DIR] [--partinfo DIR]

Newer designs (VME_112xxxxx) have no OBJ under their own number: their
geometry is filed under an item number. The links come from the folder names
in Decorations/Sorted ("11205501_28650") and from LookupTable/JSON/partinfo
files (ItemId VX0028650, SuperDesign 11205501, Name "MINI DOLL HEAD, NO. 3").
"""
from __future__ import annotations

import argparse
import json
import os

from tex2ldraw import config
from tex2ldraw.autoparts import ITEMS_DATA


def main():
    dump = config.geomdump_dir()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sorted", default=os.path.join(os.path.dirname(config.get("textures_dir")), "Sorted"))
    ap.add_argument("--partinfo", default=os.path.join(dump, "LookupTable", "JSON"))
    a = ap.parse_args()

    out: dict = {}
    if os.path.isdir(a.sorted):
        for n in os.listdir(a.sorted):
            design, _, item = n.partition("_")
            if design.isdigit() and item.isdigit():
                out.setdefault(design, {"items": []})["items"].append(item)
    if os.path.isdir(a.partinfo):
        for n in os.listdir(a.partinfo):
            try:
                with open(os.path.join(a.partinfo, n), encoding="utf-8") as f:
                    info = json.load(f)
            except (OSError, ValueError):
                continue
            design, item = info.get("SuperDesign"), (info.get("ItemId") or "").lstrip("VXvx").lstrip("0")
            if not design:
                continue
            e = out.setdefault(design, {"items": []})
            if item and item not in e["items"]:
                e["items"].append(item)
            name = (info.get("Name") or "").strip()
            if name and not name.isdigit() and "name" not in e:
                e["name"] = name.title()
    out = {d: e for d, e in sorted(out.items()) if e["items"] or e.get("name")}
    with open(ITEMS_DATA, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"), sort_keys=True)
    print(f"{len(out)} designs -> {ITEMS_DATA}")


if __name__ == "__main__":
    main()
