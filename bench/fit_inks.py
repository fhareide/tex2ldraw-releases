"""Fit data/lego_inks.json: the colour LEGO's textures give each LDraw print colour.

LEGO renders some inks far from LDConfig's value: black is #323232 in the textures,
nearer Metallic_Dark_Grey (#3E3C39) than Black (#1B2A34), so nearest-colour snapping
picks 87. bench/paired.py records, for every pair, the texture's own colour behind
each code we snapped to and which code the official LDraw pattern has there. Each of
our colours whose area the official mostly (MAJORITY) gives one code is a sample
"texture colour -> code"; a code's ink is the median of its samples, one per pair.

Inks are then added greedily, best first, while they make more of the samples
(by print area) snap to the official code; a colour only gets an ink when it pays
off, and an ink near LDConfig's own value adds nothing. palette.quantize lets a
colour match either its LDConfig value or its ink.

    python -m bench.paired -o out/paired          # writes out/paired/pairs.jsonl
    python -m bench.fit_inks out/paired/pairs.jsonl
    python -m bench.fit_inks out/paired/pairs.jsonl --check   # held-out half only, writes nothing
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import zlib

import numpy as np

from tex2ldraw.colors import candidate_colors, load_ldconfig, srgb_to_lab
from tex2ldraw.palette import NEAR_DE

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tex2ldraw", "data", "lego_inks.json")
MAJORITY = 0.6  # share of one of our colours' area the official must give one code
MIN_PAIRS = 4   # pairs a code needs samples from before it gets an ink
MIN_GAIN = 0.05  # % of sample area an ink must win back to be kept


def samples(path: str) -> list[dict]:
    """{rgb, code, ours, area, pair} per our colour whose area the official mostly gives one code."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["off_surface"] > 10:  # our part doesn't lie on the official one: its colours say nothing
                continue
            by_ours = collections.defaultdict(collections.Counter)
            for k, n in r["confusion"].items():
                g, o = map(int, k.split(">"))
                by_ours[o][g] += n
            for o, dist in by_ours.items():
                if o == 16 or str(o) not in r["inks"]:
                    continue
                g, n = dist.most_common(1)[0]
                total = sum(dist.values())
                if g != 16 and n / total >= MAJORITY:
                    out.append({"rgb": r["inks"][str(o)][:3], "code": g, "ours": o, "area": total,
                                "pair": f"{r['ldraw']}/{r['deco']}_{r['idx']}"})
    return out


def snap(lab: np.ndarray, cand: np.ndarray, codes: np.ndarray, inks: dict[int, np.ndarray]) -> np.ndarray:
    """Nearest code per sample, each code reached at its LDConfig value or its ink (as palette.quantize)."""
    d = np.linalg.norm(lab[:, None] - cand[None], axis=2)
    for i, c in enumerate(codes):
        if c in inks:
            d[:, i] = np.minimum(d[:, i], np.linalg.norm(lab - inks[c], axis=1))
    return codes[np.argmin(np.maximum(d, NEAR_DE) + np.arange(len(codes)) * 1e-9, axis=1)]


def score(ss: list[dict], cand, codes, inks) -> float:
    if not ss:
        return 0.0
    lab = srgb_to_lab(np.array([s["rgb"] for s in ss], float))
    hit = snap(lab, cand, codes, inks) == np.array([s["code"] for s in ss])
    area = np.array([s["area"] for s in ss], float)
    return float((hit * area).sum() / area.sum() * 100)


def fit(ss: list[dict], cand, codes) -> tuple[dict[int, np.ndarray], dict]:
    by_code = collections.defaultdict(dict)
    for s in ss:  # one sample per pair and code: the pair's largest
        cur = by_code[s["code"]].get(s["pair"])
        if cur is None or s["area"] > cur["area"]:
            by_code[s["code"]][s["pair"]] = s
    refs = {c: np.median(np.array([s["rgb"] for s in v.values()], float), axis=0)
            for c, v in by_code.items() if len(v) >= MIN_PAIRS and c in set(codes.tolist())}
    inks, info = {}, {}
    base = score(ss, cand, codes, inks)
    while True:
        best = None
        for c, rgb in refs.items():
            if c in inks:
                continue
            s = score(ss, cand, codes, {**inks, c: srgb_to_lab(rgb)})
            if best is None or s > best[1]:
                best = (c, s)
        if best is None or best[1] - base < MIN_GAIN:
            break
        c, s = best
        inks[c] = srgb_to_lab(refs[c])
        info[c] = {"rgb": [round(float(v)) for v in refs[c]], "pairs": len(by_code[c]), "gain": round(s - base, 2)}
        base = s
    return inks, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="?", default=os.path.join("out", "paired", "pairs.jsonl"))
    ap.add_argument("--check", action="store_true", help="fit on half the elements, score the other half; write nothing")
    ap.add_argument("-o", "--out", default=OUT)
    a = ap.parse_args(argv)
    colors = load_ldconfig()
    cl = candidate_colors(colors)
    cand = srgb_to_lab(np.array([c.rgb for c in cl], float))
    codes = np.array([c.code for c in cl])
    ss = samples(a.pairs)
    half = [zlib.crc32(s["pair"].encode()) % 2 for s in ss]
    train = [s for s, h in zip(ss, half) if h == 0]
    test = [s for s, h in zip(ss, half) if h == 1]
    print(f"{len(ss)} samples from {len({s['pair'] for s in ss})} pairs")
    inks, info = fit(train, cand, codes)
    print(f"held-out half: {score(test, cand, codes, {}):.1f}% of print area snaps to the official code, "
          f"{score(test, cand, codes, inks):.1f}% with inks fitted on the other half ({', '.join(map(str, inks))})")
    if a.check:
        return
    inks, info = fit(ss, cand, codes)
    print(f"all: {score(ss, cand, codes, {}):.1f}% -> {score(ss, cand, codes, inks):.1f}%")
    for c, v in info.items():
        rgb = "#%02X%02X%02X" % tuple(v["rgb"])
        print(f"  {c:>4} {colors[c].name:<24} LDConfig #{'%02X%02X%02X' % colors[c].rgb}  LEGO {rgb}  "
              f"{v['pairs']:>3} pairs  +{v['gain']:.2f}%")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"fitted": datetime.date.today().isoformat(), "samples": len(ss),
                   "inks": {str(c): {"name": colors[c].name, **v} for c, v in info.items()}}, f, indent=1)
        f.write("\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
