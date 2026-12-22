"""Refit the stored LEGO projection for the parts in lego_parts.SPECS (data/lego_parts.json).

    python -m bench.fit_lego_parts [part ...]
"""
import json
import os
import sys

from tex2ldraw import lego_parts

wanted = set(sys.argv[1:])
data = dict(lego_parts.stored())
for spec in lego_parts.SPECS:
    if wanted and spec.part not in wanted:
        continue
    try:
        entry = lego_parts.fit(spec)
    except (FileNotFoundError, KeyError) as e:
        print(f"{spec.part}: skipped ({e})")
        continue
    data[spec.part] = entry
    faces = ", ".join(f"{f}: {d['triangles']} tris -> {len(d['cells'])} cells, {d['coverage']:.0%} of print covered"
                      for f, d in entry["faces"].items())
    print(f"{spec.part} (fit residual {entry['residual']} LDU): {faces}")
os.makedirs(os.path.dirname(lego_parts.DATA), exist_ok=True)
with open(lego_parts.DATA, "w", encoding="utf-8") as f:
    json.dump(data, f, separators=(",", ":"))
print("wrote", lego_parts.DATA)
