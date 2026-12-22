"""Cut a printed surface out of an LDraw part.

Walks the part with BFC winding tracked. Subfiles holding no printed
triangle stay as references; the ones that do are inlined (recursively),
so the rest of the part keeps its library structure. A subfile the library
already made the part "without Patternable Surfaces" (Areas, Faces, a Half
of it: 11575's s\11575s00.dat, 69060's) is never printed on or inlined: the
pattern goes on the patternable subfiles beside it, as the library's own
patterned versions do. Its triangles are kept in `structure`, so a fit still
counts the print area they cover. A subfile "without Front and Side Surfaces"
naming every print face of the part (3817c's s\3817cs02.dat) is one too.

An inlined subfile whose printed polygons are all on one face stays a
reference while that face is plain: `plain` has the reference line, and
`with_print` the subfile's other lines, written only when the face is printed
(3817c with a plain side is s\3817cs01.dat, as the library writes it, not
s\3817cs02.dat and the side's quads; releases #37). Every inlined polygon
is written clockwise, like our printed faces; `ldraw_out.part_text` turns
them all round as it writes the part `BFC CERTIFY CCW`.

`classify(tri)` gets each triangle in world coords, wound counter-clockwise
(outward normal = (b - a) x (c - a)), and returns the print face it belongs
to, or None.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .ldraw_lib import find_file, read_text


@dataclass
class Cut:
    common: list[str] = field(default_factory=list)                 # everything that is not printed
    plain: dict[str, list[str]] = field(default_factory=dict)       # printed triangles, as plain lines
    tris: dict[str, list[np.ndarray]] = field(default_factory=dict)  # printed triangles, CCW world coords
    structure: list[np.ndarray] = field(default_factory=list)       # triangles of the subfiles without patternable surfaces
    kept: list[str] = field(default_factory=list)                   # those subfiles' names
    with_print: dict[str, list[str]] = field(default_factory=dict)  # lines written only when that face is printed
    # subfiles in `plain` as a reference: {ref, tris: [first, end) in `tris`, lines: theirs in `with_print`},
    # so one whose triangles all stay plain under the print is written as the reference again
    subs: dict[str, list[dict]] = field(default_factory=dict)


UNPATTERNABLE = re.compile(r"without\s+(patternable|decorated)", re.I)  # 3815bs01: "without Decorated Surface"
WITHOUT_SURFACES = re.compile(r"without\s+((?:\w+(?:,\s*|\s+and\s+))*\w+)\s+surfaces?\b", re.I)


def _fmt(x: float) -> str:
    s = f"{round(float(x), 4):.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pts(p: np.ndarray) -> str:
    return " ".join(_fmt(v) for v in np.asarray(p).ravel())


@lru_cache(maxsize=4096)
def unpatternable(path: str, faces: tuple[str, ...] = ()) -> bool:
    """A subfile the library made as its part without patternable surfaces (by its title): "without
    Patternable/Decorated Surface", or "without Front and Side Surfaces" naming every one of the
    part's print faces (lower case; s\3817cs01.dat, "without Front Surfaces", still has the sides)."""
    first = next((l for l in read_text(path).splitlines() if l.strip()), "")
    if UNPATTERNABLE.search(first):
        return True
    m = WITHOUT_SURFACES.search(first)
    named = {w.lower() for w in re.split(r",\s*|\s+and\s+", m.group(1))} if m else set()
    return bool(faces) and set(faces) <= named


_NEVER = lambda tri: None  # noqa: E731


@lru_cache(maxsize=4096)
def _read(path: str) -> tuple[str, tuple]:
    """(winding 'CW'/'CCW', items) with items (kind, colour, data, subfile, invertnext)."""
    winding, items, invert = "CCW", [], False
    for line in read_text(path).splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "0":
            up = [x.upper() for x in t[1:]]
            if up[:1] == ["BFC"]:
                if "INVERTNEXT" in up:
                    invert = True
                elif "CW" in up:
                    winding = "CW"
                elif "CCW" in up:
                    winding = "CCW"
            continue
        try:
            c = int(t[1])
        except (ValueError, IndexError):
            continue
        if t[0] == "1":
            items.append((1, c, np.array(list(map(float, t[2:14]))), " ".join(t[14:]), invert))
        elif t[0] in ("2", "3", "4", "5"):
            n = 4 if t[0] == "5" else int(t[0])
            items.append((int(t[0]), c, np.array(list(map(float, t[2:2 + 3 * n]))).reshape(n, 3), None, False))
        invert = False
    return winding, tuple(items)


def cut_part(name: str, classify, lib: str | None = None, faces: tuple[str, ...] = ()) -> Cut:
    """faces: the part's print faces (Front, Side), for the subfiles without them all."""
    path = find_file(name, lib)
    if path is None:
        raise FileNotFoundError(name)
    out = Cut()
    lines, _ = _walk(path, np.eye(4), False, 16, classify, lib, out, 0, tuple(f.lower() for f in faces))
    out.common = lines
    return out


def _walk(path, M, inv, col, classify, lib, out: Cut, depth, faces=()) -> tuple[list[str], bool]:
    """(lines for this file in world coords, whether it holds printed triangles)."""
    winding, items = _read(path)
    R, t = M[:3, :3], M[:3, 3]
    ccw = (winding == "CCW") ^ inv ^ (np.linalg.det(R) < 0)
    lines, printed = [], False
    for kind, c, data, sub, invnext in items:
        cc = col if c == 16 else c
        if kind == 1:
            p = find_file(sub, lib)
            if p is None or depth > 32:
                continue
            x, y, z, a, b, c2, d, e, f, g, h, i = data
            m = np.array([[a, b, c2, x], [d, e, f, y], [g, h, i, z], [0, 0, 0, 1.0]])
            W = M @ m
            sub_out = Cut()
            fixed = classify is not _NEVER and unpatternable(p, faces)
            sub_lines, sub_printed = _walk(p, W, inv ^ invnext, cc, _NEVER if fixed else classify, lib, sub_out,
                                           depth + 1, faces)
            ref = (["0 BFC INVERTNEXT"] if inv ^ invnext else []) + [f"1 {cc} {_pts(W[:3, 3])} {_pts(W[:3, :3])} {sub}"]
            out.structure += sub_out.structure  # its triangles, for the print area they cover
            out.kept += [sub] if fixed else sub_out.kept  # also the ones in a subfile (s\3817cs01.dat's cs02)
            if sub_printed and len(sub_out.plain) == 1:  # all on one face: the reference while it is plain
                (face,) = sub_out.plain
                own = sub_lines + sub_out.with_print.get(face, [])
                first = len(out.tris.get(face, []))
                out.plain.setdefault(face, []).extend(ref)
                out.with_print.setdefault(face, []).extend(own)
                out.tris.setdefault(face, []).extend(sub_out.tris.get(face, []))
                out.subs.setdefault(face, []).append({"ref": ref, "tris": [first, len(out.tris[face])], "lines": own})
                printed = True
            elif sub_printed:
                lines += sub_lines
                for k, v in sub_out.plain.items():
                    out.plain.setdefault(k, []).extend(v)
                for k, v in sub_out.with_print.items():
                    out.with_print.setdefault(k, []).extend(v)
                for k, v in sub_out.subs.items():
                    at = len(out.tris.get(k, []))
                    out.subs.setdefault(k, []).extend({**d, "tris": [d["tris"][0] + at, d["tris"][1] + at]} for d in v)
                for k, v in sub_out.tris.items():
                    out.tris.setdefault(k, []).extend(v)
                printed = True
            else:
                lines += ref
            continue
        w = data @ R.T + t
        if kind in (2, 5):
            lines.append(f"{kind} {cc} {_pts(w)}")
            continue
        world_ccw = w if ccw else w[::-1]
        halves = [world_ccw] if kind == 3 else [world_ccw[[0, 1, 2]], world_ccw[[0, 2, 3]]]
        if classify is _NEVER:
            out.structure += halves
        on = [classify(h) for h in halves]  # each half's print face (not `faces`: the subfiles need that)
        if all(fc is None for fc in on):
            lines.append(f"{kind} {cc} {_pts(world_ccw[::-1])}")
            continue
        printed = True
        if len(set(on)) == 1:  # whole polygon on one print face
            out.plain.setdefault(on[0], []).append(f"{kind} {cc} {_pts(world_ccw[::-1])}")
            out.tris.setdefault(on[0], []).extend(halves)
            continue
        for h, fc in zip(halves, on):
            ln = f"3 {cc} {_pts(h[::-1])}"
            if fc is None:
                lines.append(ln)
            else:
                out.plain.setdefault(fc, []).append(ln)
                out.tris.setdefault(fc, []).append(h)
    return lines, printed
