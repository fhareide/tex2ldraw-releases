"""Benchmark against official LDraw patterns made from the same LEGO prints.

Pairs come from data the repo already has: a decorated element in a Builder app
set (data/builder_parts.json.gz) names its decoration textures; Rebrickable's
elements dump gives the element's print part (3626cpr3774), and
data/rebrickable_ldraw.json that print's LDraw pattern (3626cp9a). Pairs whose
pattern is in the library are kept.

Each texture is converted the way batch.py and the UI do (tiles on their top,
the head, torso, stored and fitted parts on their surfaces, with the element's
colour as --main-color), and both parts are flattened through the library and
compared in 3D: points are sampled on the print of either part, and at each one
the colour of the nearest surface of the other is looked up. Unlike official.py
and curved.py, which re-convert a pattern drawn from LDraw, this starts from
LEGO's own texture, so it measures what an LDraw author would see.

An element can be an assembly (legs with hips: hips, left leg, right leg, each
printed); its parts are converted one by one and placed where the official
pattern places their moulds. Moulds of the official assembly we make no part
for (a torso's plain arms and hands) are left out of the comparison.

    python -m bench.paired --limit 40
    python -m bench.paired --part 3626c --jobs 8 -o out/paired

print is colour agreement over the print of either part, shape the same
ignoring which colour (so outline errors and colour errors can be told apart).
Writes pairs.csv (one row per pair), confusion.json (official code -> our
code, by print area) and pairs.jsonl (per pair: the confusion and the texture's
colour behind each of our codes, for bench/fit_inks.py) to the output folder.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import os
import re
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.spatial import cKDTree

from tex2ldraw import autoparts, builder_app, ldraw_lib
from tex2ldraw.batch import NAME_RE, TILES, _one, _one_curved
from tex2ldraw.colors import lego_colors
from tex2ldraw.pipeline import Options, load_ldconfig, quantize_image
from tex2ldraw.surfaces import CURVED_PARTS

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tex2ldraw", "data")
NEAR = 0.5  # LDU: farther than this from the other part counts as "no surface there"
IDENTITY = "0 0 0 1 0 0 0 1 0 0 0 1"


def pairs() -> list[dict]:
    """Elements with an official LDraw pattern: {ldraw, element, print, subs, colors, deco, idx, design}.

    subs are the element's decorated parts, each {deco, idx, design, faces, color}: one for
    a tile or a head, several for an assembly. colors are the LDraw colours of all its
    parts, printed or not.
    """
    elements = {r["element_id"]: r["part_num"] for r in builder_app._csv("elements")}
    with open(os.path.join(DATA, "rebrickable_ldraw.json"), encoding="utf-8") as f:
        to_ldraw = json.load(f)["ldraw"]
    with gzip.open(os.path.join(DATA, "builder_parts.json.gz")) as f:
        sets = json.load(f)["sets"]
    lego = lego_colors()
    out = {}
    for s in sets.values():
        for e in s["elements"]:
            rb = elements.get(e[0])
            pattern = next((p for p in to_ldraw.get(rb, []) if ldraw_lib.find_file(p + ".dat")), None) if rb else None
            if pattern is None:
                continue
            groups: dict[tuple, dict] = {}
            for _design, _rev, color, decos in e[5]:
                for stem, _drev, _face in decos:
                    m = NAME_RE.match(stem + ".png")
                    if not m or autoparts._texture_path(stem + ".png") is None:
                        continue
                    deco, idx, design, face = m.groups()
                    g = groups.setdefault((deco, idx, design), {"deco": deco, "idx": idx, "design": design,
                                                                "faces": {}, "color": lego.get(color)})
                    g["faces"][face.capitalize()] = stem + ".png"
            if not groups:
                continue
            subs = [groups[k] for k in sorted(groups)]
            colors = sorted({lego[c] for _, _, c, _ in e[5] if c in lego})
            out.setdefault((pattern, tuple(sorted(groups))), {
                "ldraw": pattern, "element": e[0], "print": rb, "subs": subs, "colors": colors,
                "deco": subs[0]["deco"], "idx": subs[0]["idx"], "design": "+".join(x["design"] for x in subs)})
    return sorted(out.values(), key=lambda p: (p["ldraw"], p["deco"], p["idx"]))


def convert(sub: dict, out_dir: str) -> tuple[str, str] | None:
    """(LDraw part, our file) for one decorated part, written to out_dir; None when no part of ours takes it."""
    folder = os.path.dirname(autoparts._texture_path(next(iter(sub["faces"].values()))))
    extra = ["--main-color", str(sub["color"])] if sub["color"] is not None else []
    top = sub["faces"].get("Top")
    if sub["design"] in TILES and top:
        tile = TILES[sub["design"]]
        return tile[0], _one(os.path.join(folder, top), out_dir, sub["deco"], sub["idx"], tile, extra, False)["output"]
    if sub["design"] not in CURVED_PARTS and not autoparts.ensure(sub["design"], sub["faces"]):
        return None
    part, surfaces = CURVED_PARTS[sub["design"]]
    faces = {f: n for f, n in sub["faces"].items() if f in surfaces}
    if not faces:
        return None
    return part, _one_curved(folder, faces, out_dir, sub["deco"], sub["idx"], sub["design"], extra, False)["output"]


def family(name: str) -> str:
    """The plain part a pattern is printed on: 3626cp01 -> 3626c, s\\973p9b.dat -> 973."""
    name = re.sub(r"\.dat$", "", name.replace("\\", "/").split("/")[-1].lower())
    return re.split(r"p(?=[0-9a-z]+$)", name, maxsplit=1)[0]


def assemble(ours: list[tuple[str, str]], official: str) -> tuple[str, str]:
    """Our parts and the official pattern as two LDraw texts in the same frame.

    An assembly's pattern (76382p0032: torso, arms, hands; 73200bp0a: hips and legs)
    references a printed part per mould; ours are separate parts at their own origins,
    so each goes where the official places its mould, and the official keeps only the
    moulds we made.
    """
    text = ldraw_lib.read_text(official)
    whole = family(os.path.basename(official))
    parts = {p.lower() for p, _ in ours}
    if whole in parts:  # not an assembly: the pattern is the part
        return "\n".join(f"1 16 {IDENTITY} {os.path.basename(path)}" for _, path in ours), text
    refs, kept = {}, []
    for line in text.splitlines():
        t = line.split()
        if len(t) >= 15 and t[0] == "1":
            fam = family(" ".join(t[14:]))
            refs.setdefault(fam, " ".join(t[2:14]))
            if fam not in parts:
                continue
        kept.append(line)
    if not parts & set(refs):  # none of our moulds is in it (a different mould for the same piece): all of it
        kept = text.splitlines()
    return ("\n".join(f"1 16 {refs.get(p.lower(), IDENTITY)} {os.path.basename(path)}" for p, path in ours),
            "\n".join(kept))


def flat(text: str, dirs: tuple[str, ...], mains: set[int]):
    """Triangles, colours and printed face count of a part, studs left out, the element's colours as 16."""
    f = ldraw_lib.flatten_text(text, extra_dirs=dirs, skip=ldraw_lib.STUD_RE.match)
    cols = f.tri_colors.copy()
    cols[np.isin(cols, list(mains))] = 16
    faces = int(np.sum((cols != 16) & (f.tri_quad != 2)))  # a quad is two triangles, one face
    return f.tris, cols, faces


def sample(tris: np.ndarray, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """n points spread over the triangles by area, and the triangle each lies on."""
    if not len(tris):
        return np.zeros((0, 3)), np.zeros(0, int)
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    if area.sum() <= 0:
        return np.zeros((0, 3)), np.zeros(0, int)
    i = rng.choice(len(tris), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tris[i]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0]), i


def rot_y(quarter: int) -> np.ndarray:
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][quarter]
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def compare(ours: str, official: str, dirs: tuple[str, ...], mains: set[int], n: int = 40000, seed: int = 0) -> dict:
    """Print agreement, trying the official pattern turned about Y in quarter turns as well.

    A tile printed upside down is the same part, and LDraw authors and LEGO don't always
    agree which way is up. A turn only counts when the turned part still lies on ours
    (off-surface no worse than unturned), so a head's front never lands on its back.
    """
    (ot, oc, of), (gt, gc, gf) = flat(ours, dirs, mains), flat(official, dirs, mains)
    if not len(ot) or not len(gt):
        raise ValueError("no faces in " + ("ours" if not len(ot) else "the official pattern"))
    best = base_off = None
    for quarter in range(4):
        r = _compare(ot, oc, gt @ rot_y(quarter).T, gc, n, seed)
        r["turned"] = quarter * 90
        if best is None or (r["print_agree"] > best["print_agree"] and r["off_surface"] <= base_off + 2):
            best = r
        if quarter == 0:
            base_off = r["off_surface"]
    best.update({"faces_ours": of, "faces_official": gf, "colors_ours": sorted(set(oc[oc != 16].tolist())),
                 "colors_official": sorted(set(gc[gc != 16].tolist()))})
    return best


def _compare(ot, oc, gt, gc, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    refs = []
    for tris, cols in ((ot, oc), (gt, gc)):
        pts, i = sample(tris, n * 8, rng)
        refs.append((cKDTree(pts), cols[i]))

    def label(pts, ref):
        d, j = ref[0].query(pts)
        return np.where(d <= NEAR, ref[1][j], -1)

    # the print of either part, sampled by area: our printed points plus the official's
    q = [sample(t[c != 16], n, rng)[0] for t, c in ((ot, oc), (gt, gc))]
    pts = np.concatenate(q)
    mine, theirs = label(pts, refs[0]), label(pts, refs[1])
    both = (mine >= 0) & (theirs >= 0)
    printed = both & ((mine != 16) | (theirs != 16))
    ours_print = np.arange(len(q[0]))
    official_print = len(q[0]) + np.arange(len(q[1]))
    op, gp = ours_print[both[ours_print]], official_print[both[official_print]]
    conf = collections.Counter(zip(theirs[printed].tolist(), mine[printed].tolist()))
    return {
        "print_agree": float((mine == theirs)[printed].mean() * 100) if printed.any() else 0.0,
        # printed where the official is printed, whatever the colour: the outlines, apart from colour choice
        "shape_agree": float(((mine != 16) == (theirs != 16))[printed].mean() * 100) if printed.any() else 0.0,
        # how much of the official print we reproduce, and how much of ours it has
        "recall": float((mine[gp] == theirs[gp]).mean() * 100) if len(gp) else 0.0,
        "precision": float((mine[op] == theirs[op]).mean() * 100) if len(op) else 0.0,
        "off_surface": float((~both).mean() * 100) if len(both) else 0.0,  # print with no surface of the other part beside it
        "confusion": {f"{a}>{b}": int(c) for (a, b), c in conf.items()}, "points": int(printed.sum()),
    }


def inks(p: dict) -> dict[str, list[float]]:
    """Our code -> [r, g, b, pixels]: the texture's own colour of everything snapped to that code.

    With the confusion this says which colour LEGO's renderer gives the ink an LDraw author
    calls, say, Black (bench/fit_inks.py).
    """
    colors = load_ldconfig()
    acc: dict[int, np.ndarray] = {}
    for x in p["subs"]:
        for name in x["faces"].values():
            q = quantize_image(autoparts._texture_path(name), Options(), colors, placed=False)
            for rgb, code, n in zip(q.cluster_rgb, q.cluster_codes, q.cluster_pixels):
                a = acc.setdefault(int(code), np.zeros(4))
                a += [*(rgb.astype(float) * n), n]
    return {str(c): [*(a[:3] / max(a[3], 1)).round(1).tolist(), int(a[3])] for c, a in acc.items() if a[3]}


def job(p: dict, out_dir: str) -> dict:
    row = {k: p[k] for k in ("ldraw", "deco", "idx", "design", "element", "print")}
    row["color"] = ",".join(str(x["color"]) for x in p["subs"])
    row["faces"] = ",".join(f for x in p["subs"] for f in sorted(x["faces"]))
    try:
        ours = [o for o in (convert(x, out_dir) for x in p["subs"]) if o]
        if not ours:
            return {**row, "error": "no part of ours for this design"}
        row["ours"] = "+".join(os.path.basename(path) for _, path in ours)
        official = ldraw_lib.find_file(p["ldraw"] + ".dat")
        ours_text, official_text = assemble(ours, official)
        dirs = (out_dir, os.path.dirname(official))
        return {**row, **compare(ours_text, official_text, dirs, set(p["colors"])), "inks": inks(p)}
    except Exception as e:  # one bad pair must not stop the run
        return {**row, "error": f"{type(e).__name__}: {e}"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=os.path.join("out", "paired"))
    ap.add_argument("--part", help="only patterns of this LDraw part, e.g. 3626c or 3069b")
    ap.add_argument("--only", help="only these patterns, comma-separated (e.g. 3069bp02,16925p05)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--list", action="store_true", help="only list the pairs")
    a = ap.parse_args(argv)
    ps = pairs()
    if a.part:
        ps = [p for p in ps if family(p["ldraw"]) == a.part.lower()]
    if a.only:
        only = {x.strip().lower() for x in a.only.split(",")}
        ps = [p for p in ps if p["ldraw"].lower() in only]
    if a.limit:
        ps = ps[:a.limit]
    if a.list:
        for p in ps:
            print(f"{p['ldraw']:<18} {p['deco']}_{p['idx']}  design {p['design']}  colours {p['colors']}  "
                  f"{','.join(f for x in p['subs'] for f in sorted(x['faces']))}")
        print(f"\n{len(ps)} pairs: " + ", ".join(f"{k} {v}" for k, v in
                                               collections.Counter(family(p["ldraw"]) for p in ps).most_common()))
        return
    os.makedirs(a.out, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(job, p, a.out) for p in ps]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            msg = r.get("error") or (f"print {r['print_agree']:6.2f}%  shape {r['shape_agree']:6.2f}%  "
                                     f"recall {r['recall']:6.2f}%  turned {r['turned']:>3}  "
                                     f"off-surface {r['off_surface']:5.1f}%  faces {r['faces_ours']:>5} vs {r['faces_official']:>5}")
            print(f"[{k}/{len(ps)}] {r['ldraw']:<16} {r['deco']}_{r['idx']}  {msg}", flush=True)

    ok = [r for r in rows if "error" not in r]
    keys = ["ldraw", "ours", "deco", "idx", "design", "faces", "color", "element", "print", "print_agree",
            "shape_agree", "recall", "precision", "off_surface", "turned", "faces_ours", "faces_official",
            "colors_ours", "colors_official", "error"]
    with open(os.path.join(a.out, "pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["ldraw"], r["deco"], r["idx"])))
    with open(os.path.join(a.out, "pairs.jsonl"), "w", encoding="utf-8") as f:
        for r in ok:
            f.write(json.dumps({k: r[k] for k in ("ldraw", "deco", "idx", "element", "color", "print_agree",
                                                  "shape_agree", "off_surface", "confusion", "inks")}) + "\n")
    conf = collections.Counter()
    for r in ok:
        conf.update(r["confusion"])
    with open(os.path.join(a.out, "confusion.json"), "w", encoding="utf-8") as f:
        json.dump(dict(conf.most_common()), f, indent=0)

    if not ok:
        print("\nno pairs compared")
        return
    print(f"\n{len(ok)} of {len(rows)} pairs compared"
          + (f" ({len(rows) - len(ok)} not: " + "; ".join(f"{e} x{n}" for e, n in collections.Counter(
              r["error"] for r in rows if "error" in r).most_common(4)) + ")" if len(ok) < len(rows) else ""))
    print(f"{'part':<10} {'pairs':>5} {'print':>7} {'shape':>7} {'recall':>7} {'off-surf':>8} {'faces':>6}")
    by = collections.defaultdict(list)
    for r in ok:
        by[family(r["ldraw"])].append(r)
    for fam, rs in sorted(by.items(), key=lambda kv: -len(kv[1])) + [("all", ok)]:
        ratio = [r["faces_ours"] / r["faces_official"] for r in rs if r["faces_official"]]
        print(f"{fam:<10} {len(rs):>5} {st.median(r['print_agree'] for r in rs):>6.1f}% "
              f"{st.median(r['shape_agree'] for r in rs):>6.1f}% {st.median(r['recall'] for r in rs):>6.1f}% "
              f"{st.median(r['off_surface'] for r in rs):>7.1f}% {st.median(ratio) if ratio else 0:>5.2f}x")
    wrong = [(k, v) for k, v in conf.most_common() if k.split(">")[0] != k.split(">")[1]]
    total = sum(conf.values())
    print("\ncolour mix-ups by print area (official > ours):")
    for k, v in wrong[:12]:
        print(f"  {k:<10} {v / total * 100:5.2f}%")
    print("\nworst pairs:")
    for r in sorted(ok, key=lambda r: r["print_agree"])[:8]:
        print(f"  {r['ldraw']:<16} {r['ours']:<24} print {r['print_agree']:6.2f}%  shape {r['shape_agree']:6.2f}%  "
              f"off-surface {r['off_surface']:5.1f}%")
    print(f"\nwrote {os.path.join(a.out, 'pairs.csv')}, confusion.json and pairs.jsonl")


if __name__ == "__main__":
    sys.exit(main())
