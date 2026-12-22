"""Batch-convert decoration textures for tiles, minifig torsos, heads, hips, legs and round tiles.

Texture names look like  <decoration>_<index>_VME_<designID>_<kind>_<face>_<n>.png
where designID is 1100 followed by the LEGO part number (11003069 -> 3069).
All printed faces of the same decoration (Front/Back, Front/Side) become one part.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from PIL import Image

from .builder_app import pattern_title
from .cli import build_parser, run
from .lego_parts import BY_DESIGN
from .surfaces import CURVED_PARTS, PART_TITLES

# design ID -> (LDraw part, studs along X, studs along Z, base subpart without top face)
TILES = {
    "11003070": ("3070b", 1, 1, r"s\3070bs01.dat"),
    "11003069": ("3069b", 2, 1, r"s\3069bs01.dat"),
    "11063864": ("63864", 3, 1, r"s\63864s01.dat"),
    "11002431": ("2431", 4, 1, r"s\2431s01.dat"),
    "11006636": ("6636", 6, 1, r"s\6636s01.dat"),
    "11003068": ("3068b", 2, 2, r"s\3068bs01.dat"),
    "11087079": ("87079", 4, 2, r"s\87079s01.dat"),
}

NAME_RE = re.compile(r"^(\d+)_(\d+)_VME_(\d+)_[^_]+_(.+?)_\d+\.png$", re.I)


KINDS = {"tiles", "torso", "head"} | {s.kind for s in BY_DESIGN.values()}


def plan(folder: str, kinds=KINDS, names=None):
    """Jobs: ("tile", file, deco, idx, tile spec) or ("curved", {face: file}, deco, idx, design).
    names: only these files of the folder (set_prints makes one part's print)."""
    curved: dict[tuple, dict[str, str]] = {}
    for fn in sorted(os.listdir(folder) if names is None else names):
        m = NAME_RE.match(fn)
        if not m:
            continue
        deco, idx, design, face = m.groups()
        if design in TILES and face.lower() == "top" and "tiles" in kinds:
            yield "tile", fn, deco, idx, TILES[design]
        elif design in CURVED_PARTS:
            kind = next(iter(CURVED_PARTS[design][1].values())).split("-")[0]
            face = face.capitalize()
            if kind in kinds and face in CURVED_PARTS[design][1]:
                curved.setdefault((deco, idx, design), {})[face] = fn
    for (deco, idx, design), faces in curved.items():
        yield "curved", faces, deco, idx, design


def _name(part: str, deco: str, idx: str) -> str:
    return f"{part}p{deco}" + (f"_{idx}" if idx != "0" else "")


def _one_curved(folder: str, faces: dict[str, str], out_dir: str, deco: str, idx: str, design: str,
                extra: list[str], preview: bool) -> dict:
    part, surfaces = CURVED_PARTS[design]
    name = _name(part, deco, idx)
    order = [f for f in surfaces if f in faces]  # Front first
    first = order[0]
    argv = [os.path.join(folder, faces[first]), "-o", os.path.join(out_dir, name + ".dat"),
            "--surface", surfaces[first], "--title", pattern_title(PART_TITLES.get(part, part), deco)] + extra
    for f in order[1:]:
        argv += ["--also", f"{surfaces[f]}={os.path.join(folder, faces[f])}"]
    if preview:
        argv += ["--preview", os.path.join(out_dir, name + ".png")]
    stats = run(build_parser().parse_args(argv))
    stats["source"] = ",".join(faces[f] for f in sorted(faces))
    return stats


def _one(src: str, out_dir: str, deco: str, idx: str, tile, extra: list[str], preview: bool) -> dict:
    part, sx, sz, base = tile
    name = _name(part, deco, idx)
    out = os.path.join(out_dir, name + ".dat")
    w, h = Image.open(src).size
    argv = [src, "-o", out, "--tile", f"{sx}x{sz}", "--base", base,
            "--title", pattern_title(f"Tile {sz} x {sx}", deco)] + extra
    if preview:
        argv += ["--preview", os.path.join(out_dir, name + ".png")]
    stats = run(build_parser().parse_args(argv))
    # Texture aspect should match the tile; flag ones that would be stretched.
    stats["aspect_mismatch"] = abs((w / h) / (sx / sz) - 1) > 0.05
    stats["source"] = os.path.basename(src)
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tex2ldraw-batch", description=__doc__)
    ap.add_argument("folder")
    ap.add_argument("-o", "--out", default="out/tiles")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--parts", default="tiles,torso,head", help="comma list of: " + ", ".join(sorted(KINDS)))
    a, extra = ap.parse_known_args(argv)
    os.makedirs(a.out, exist_ok=True)
    work = list(plan(a.folder, set(a.parts.split(","))))
    if a.limit:
        work = work[:a.limit]
    print(f"{len(work)} parts -> {a.out}")
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {}
        for kind, src, deco, idx, spec in work:
            if kind == "tile":
                f = ex.submit(_one, os.path.join(a.folder, src), a.out, deco, idx, spec, extra, a.preview)
            else:
                f = ex.submit(_one_curved, a.folder, src, a.out, deco, idx, spec, extra, a.preview)
            futs[f] = src if isinstance(src, str) else ",".join(src.values())
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as e:  # keep going; report at the end
                rows.append({"source": futs[f], "error": repr(e)})
            if i % 25 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)}", flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(a.out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, keys)
        wr.writeheader()
        wr.writerows(rows)
    errors = [r for r in rows if "error" in r]
    cracked = [r for r in rows if r.get("open_edges") or r.get("overused_edges")]
    print(f"done: {len(rows) - len(errors)} ok, {len(errors)} errors, {len(cracked)} with mesh issues")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
