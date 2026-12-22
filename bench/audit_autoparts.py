"""How every design in the texture folders is matched: fitted to an LDraw part, built from
the original geometry, or not found. Fits are cached like the app's, so a second run is quick.

    python -m bench.audit_autoparts [design ...]      (design: 11002449 or 2449)

Prints one line per design (worst first) and a count of each outcome.
"""
import os
import sys
import time

from tex2ldraw import autoparts, builder_app, config, lego_parts
from tex2ldraw.batch import NAME_RE

wanted = {a if len(a) == 8 else "11" + a.zfill(6) for a in sys.argv[1:]}
faces: dict = {}
for d in (builder_app.textures_dir(), config.get("textures_dir")):
    if d and os.path.isdir(d):
        for f in os.listdir(d):
            m = NAME_RE.match(f)
            if m and (not wanted or m.group(3) in wanted):
                faces.setdefault(m.group(3), {}).setdefault(m.group(4).capitalize(), f)

rows = []
for design in sorted(faces):
    if design in lego_parts.BY_DESIGN and not lego_parts.AUTO.get(lego_parts.BY_DESIGN[design].part):
        rows.append((3, design, "stored", lego_parts.BY_DESIGN[design].part, 1.0, "hand-listed part"))
        continue
    t = time.time()
    try:
        spec = autoparts.ensure(design, faces[design])
    except Exception as e:  # noqa: BLE001 - report it and go on
        rows.append((0, design, "error", "", 0.0, f"{type(e).__name__}: {e}"))
        continue
    if spec is None:
        objs = " / ".join(s + ".obj" for s in autoparts.obj_stems(design))
        rows.append((0, design, "no OBJ", "", 0.0, f"no {objs} in the GeomDump or Builder app folder"))
        continue
    r = autoparts.fit_report(design) or {}
    cover = min(r.get("coverage", {}).values() or [0.0])
    status = "original" if r.get("original") else "fitted"
    rows.append((1 if status == "original" else 2, design, status, spec.part, cover, r.get("reason", "")))
    print(f"  {design}: {status} ({time.time() - t:.1f} s)", file=sys.stderr, flush=True)

rows.sort(key=lambda r: (r[0], r[4], r[1]))
print(f"{'design':<10} {'status':<9} {'part':<10} {'cover':>5}  reason")
for _, design, status, part, cover, reason in rows:
    print(f"{design:<10} {status:<9} {part:<10} {cover:>5.0%}  {reason}")
counts: dict = {}
for r in rows:
    counts[r[2]] = counts.get(r[2], 0) + 1
print(", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
