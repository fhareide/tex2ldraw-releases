"""Real photos of heads: Zack Uhlenhuth's tracer and Nano Banana against the official LDraw prints.

    python -m bench.photo_heads FOLDER [--out DIR]

FOLDER holds the two comparison pictures from the LDraw forum (topic 8079) and the Gemini sheets made
from their photos. The pictures aren't ours, so nothing of them is kept in the repository.

Every result is laid over the official print first (move, scale, turn, slight skew), so the numbers are
kinder than the overlaps in the topic, which have no such step. The official prints are themselves drawn
by hand, so outlines count as the same within 2% of the print's size.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from bench.photo_cleanup import KEY, STYLE, _lab, fit_size, read, score, write

YELLOW, GREY = (255, 205, 0), (200, 200, 200)
# picture, tops of the rows, their height, then left and right of photo / trace / official print
FORUM = [("head_tracer_showcase.jpg", (71, 303, 535, 767, 999, 1231), 219, ((0, 219), (241, 742), (766, 1266))),
         ("head_tracer_unseen.jpg", (123, 355, 587, 819, 1051, 1284, 1516), 218, ((0, 216), (238, 682), (706, 1149)))]
SHEET15, SHEET6 = "Gemini_Generated_Image_5aef0a42e116eeda.jpeg", "Gemini_Generated_Image_69aeea5489347ba6.jpeg"
BLACK = 12    # the last head is black plastic, its official print is drawn on yellow: not comparable


def bare(rgb: np.ndarray, *plastics, limit: float = 30) -> np.ndarray:
    """The picture with its bare plastic made magenta."""
    out = rgb.copy()
    lab = _lab(rgb)
    for p in plastics:
        out[np.linalg.norm(lab - _lab(np.uint8([[p]])), axis=-1) < limit] = KEY
    return out


def plastic(rgb: np.ndarray, like=YELLOW) -> np.ndarray:
    """The picture's own shade of a plastic colour."""
    near = np.linalg.norm(_lab(rgb) - _lab(np.uint8([[like]])), axis=-1) < 30
    return np.median(rgb[near], axis=0).astype(np.uint8)


def load(folder: str):
    photos, rounds, truth = [], {"tracer": {}, "sheet of 15": {}, "sheet of 6": {}}, []
    for name, tops, high, cols in FORUM:
        img = read(os.path.join(folder, name))
        for y in tops:
            a, b, c = (img[y + 2:y + high - 2, l + 2:r - 2] for l, r in cols)
            rounds["tracer"][len(photos)] = bare(b, GREY, limit=8)
            photos.append(a)
            truth.append(bare(c, YELLOW))
    img = read(os.path.join(folder, SHEET15))
    for i in range(13):
        x, y = 29 + 278.5 * (i % 3), 29 + 224.6 * (i // 3)
        p = img[round(y) + 3:round(y) + 193, round(x) + 3:round(x) + 247]
        rounds["sheet of 15"][i] = bare(p, plastic(p, (32, 32, 32) if i == BLACK else YELLOW))
    img = read(os.path.join(folder, SHEET6))
    for i in range(6):
        x, y = 128 + 512 * (i % 2), 72 + 341.7 * (i // 2)
        p = img[round(y) + 4:round(y) + 212, round(x) + 4:round(x) + 252].copy()
        yy, xx = np.mgrid[0:208, 0:248]                 # outside the head's round corners
        corner = np.hypot((47 - np.minimum(xx, 247 - xx)).clip(0), (47 - np.minimum(yy, 207 - yy)).clip(0)) > 44
        yellow = plastic(p)
        p[corner] = yellow
        rounds["sheet of 6"][i] = bare(p, yellow)
    return photos, rounds, truth


def rgba(keyed_rgb: np.ndarray) -> np.ndarray:
    return np.dstack([keyed_rgb, np.where((keyed_rgb == KEY).all(-1), 0, 255).astype(np.uint8)])


def _score(job):
    cv2.setNumThreads(1)
    name, i, t, result = job
    return name, i, *score(rgba(t), result, tolerance=0.02)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", default=os.path.join("out", "photo_heads"))
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    photos, rounds, truth = load(a.folder)
    # Two checks of the scoring itself: the print against itself, and against the next head's.
    rounds = {**rounds, "check: same print": dict(enumerate(truth)),
              "check: another head": {i: truth[(i + 1) % 12] for i in range(12)}}
    shown = list(rounds)[:3]
    page = [STYLE, "<title>Real heads</title><h1>Real heads</h1><p>overlap: printed area both have / either has · kept: official "
            "outlines found · true: its outlines that are official</p><table><tr><th><th>Photo"
            + "".join(f"<th>{n}" for n in shown) + "<th>Official print"]
    got: dict[str, dict[int, dict]] = {n: {} for n in rounds}
    laid = {}
    with ProcessPoolExecutor(4) as pool:
        for n, i, s, picture in pool.map(_score, [(n, i, truth[i], r) for n, rs in rounds.items() for i, r in rs.items()]):
            got[n][i], laid[n, i] = s, picture
    for i, (photo, t) in enumerate(zip(photos, truth)):
        write(f"{out}/photos/{i + 1:02d}.png", cv2.resize(photo, None, fx=4, fy=4, interpolation=cv2.INTER_LANCZOS4))
        write(f"{out}/official/{i + 1:02d}.png", fit_size(t))
        row = f"<tr><td>{i + 1:02d}<td><img src='photos/{i + 1:02d}.png'>"
        for n, results in rounds.items():
            cell = "<td>"
            if i in results:
                s = got[n][i]
                fn = f"laid/{n.replace(' ', '_')}/{i + 1:02d}.png"
                if n in shown:
                    write(f"{out}/{fn}", laid[n, i])
                    cell += f"<img src='{fn}'><br>overlap {s['overlap']:.0%}, kept {s['kept']:.0%}, true {s['true']:.0%}"
            row += cell if n in shown else ""
        page.append(row + f"<td><img src='official/{i + 1:02d}.png'>")
    print("overlap " + "".join(f"{n:>22}" for n in rounds))
    for i in range(13):
        print(f"{i + 1:02d}      " + "".join(f"{got[n][i]['overlap']:>22.0%}" if i in got[n] else f"{'':>22}" for n in rounds))
    for label, use in (("first 6", range(6)), ("next 6 (tracer not tuned on)", range(6, 12)), ("all 12 yellow", range(BLACK))):
        print(f"\nmean of {label}")
        for n in rounds:
            r = [got[n][i] for i in use if i in got[n]]
            if len(r) == len(use):
                print(f"  {n:<20}" + "  ".join(f"{k} {np.mean([s[k] for s in r]):.2f}" for k in r[0]))
    with open(f"{out}/report.html", "w", encoding="utf8") as f:
        f.write("\n".join(page) + "</table>")
    print(f"\nOpen {out}/report.html")


if __name__ == "__main__":
    main()
