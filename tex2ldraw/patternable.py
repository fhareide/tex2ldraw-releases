"""Print that falls on a part's subfiles "without Patternable Area".

The library makes a part that takes prints as subfiles: the surfaces a pattern replaces, and the
rest of it, titled "without Patternable Surfaces" (Areas, a Half of it), which no pattern touches
(partcut). A print that reaches past the patternable ones is cut off there. `held_back` finds the
polygons of those subfiles that LEGO's print lies on; `adapted` writes the subfiles again with
those polygons moved to the patternable subfile beside them, for the Parts Tracker.
"""
from __future__ import annotations

import datetime
import os
import re
from functools import lru_cache

import numpy as np

from . import config, lego_parts
from .ldraw_lib import find_file, read_text
from .partcut import unpatternable

LEAST = 0.05   # LDU2 of print on a polygon before it counts as holding print
SAMPLE = 1.0   # LDU: a polygon is read at points about this far apart
OPAQUE = 0.5   # the print's alpha from which a point is printed


def _items(path: str) -> tuple[str, list]:
    """(winding, [(line number, kind, colour, data, subfile, invertnext)]) of an LDraw file: every
    line of type 1 to 5, by where it is in the text."""
    winding, items, invert = "CCW", [], False
    for no, line in enumerate(read_text(path).splitlines()):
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
            if t[0] == "1":
                items.append((no, 1, c, np.array(list(map(float, t[2:14]))), " ".join(t[14:]), invert))
            elif t[0] in ("2", "3", "4", "5"):
                n = 4 if t[0] == "5" else int(t[0])
                items.append((no, int(t[0]), c, np.array(list(map(float, t[2:2 + 3 * n]))).reshape(n, 3), None, False))
        except (ValueError, IndexError):
            pass
        invert = False
    return winding, items


def _matrix(d: np.ndarray) -> np.ndarray:
    x, y, z, a, b, c, e, f, g, h, i, j = d
    return np.array([[a, b, c, x], [e, f, g, y], [h, i, j, z], [0, 0, 0, 1.0]])


def polygons(part: str, faces: tuple[str, ...] = ()) -> list[dict]:
    """Every triangle and quad of the part's subfiles without patternable surfaces, in the part's
    frame: [{sub, parent, ref, path, line, direct, poly (CCW, outward)}]. sub: the subfile's name as
    its parent (the file at `parent`) refers to it, in that file's line `ref`; path and line: where
    the polygon is written; direct: in the subfile itself, not in a file it refers to."""
    top = find_file(part if part.lower().endswith(".dat") else part + ".dat")
    out: list[dict] = []
    faces = tuple(f.lower() for f in faces)

    def walk(path, M, inv, within, depth):
        winding, items = _items(path)
        R, t = M[:3, :3], M[:3, 3]
        ccw = (winding == "CCW") ^ inv ^ (np.linalg.det(R) < 0)
        for no, kind, _c, data, sub, invnext in items:
            if kind == 1:
                p = find_file(sub)
                if p is None or depth > 32:
                    continue
                inside = within
                if within is None and unpatternable(p, faces):
                    inside = {"sub": sub, "parent": path, "ref": no, "file": p}
                walk(p, M @ _matrix(data), inv ^ invnext, inside, depth + 1)
            elif kind in (3, 4) and within is not None:
                w = data @ R.T + t
                out.append({"sub": within["sub"], "parent": within["parent"], "ref": within["ref"], "path": path,
                            "line": no, "direct": path == within["file"], "poly": w if ccw else w[::-1]})
    if top:
        walk(top, np.eye(4), False, None, 0)
    return out


def _meshes(spec, entry: dict) -> dict:
    from .geomdump import part_mesh
    meshes, _ = part_mesh(spec.dump or lego_parts.design_number(spec.design), lego_parts.real_part(spec.part) + ".dat", config.geomdump_dir(),
                          search=bool(entry.get("search")), tilt_x=spec.tilt_x, mirror_x=spec.mirror_x, turn=tuple(spec.turn))
    return meshes


def held_back(spec, image: str) -> dict | None:
    """The print of the texture file `image` on the part's subfiles without patternable surfaces:
    {"area": LDU2 of print there, "polys": [the polygons of `polygons` holding print, each with its
    "area"], "files": [{sub, title, polys, nested, area}]}; None for a part with no such subfile, or
    one not fitted to an LDraw part."""
    entry = lego_parts.AUTO.get(spec.part) or lego_parts.stored().get(spec.part) or {}
    if entry.get("original") or not entry.get("unpatternable"):
        return None
    try:
        stamp = os.path.getmtime(image)
    except OSError:
        return None
    return _held(spec, image, stamp, bool(entry.get("search")), tuple(sorted(entry["unpatternable"])))


@lru_cache(maxsize=32)
def _held(spec, image: str, _stamp: float, search: bool, _subs: tuple) -> dict:
    from PIL import Image
    entry = {"search": search}
    deco, _whole, _hollow, judge = lego_parts.judging(spec, _meshes(spec, entry))
    alpha = np.asarray(Image.open(image).convert("RGBA"))[..., 3] / 255.0
    h, w = alpha.shape
    held, files = [], {}
    for p in polygons(lego_parts.real_part(spec.part), tuple(f for f, _ in spec.faces)):
        poly, area = p["poly"], 0.0
        for half in ([poly] if len(poly) == 3 else [poly[[0, 1, 2]], poly[[0, 2, 3]]]):
            face = judge(half, lego_parts.AGREE)
            if face is None:
                continue
            dt, duv, dn = deco[face]
            n = lego_parts._normals(half[None])[0]
            cand = np.nonzero(dn @ n > 0.3)[0]
            if not len(cand):
                continue
            parts = lego_parts._split(half, SAMPLE)
            cen = np.array([s.mean(0) for s in parts])
            _, k = lego_parts._closest(cen, dt[cand])
            on = 0
            for c, i in zip(cen, cand[k]):
                u, v = lego_parts._uv_at(c, dt[i], duv[i])
                on += alpha[min(h - 1, max(0, int((1 - v) * h))), min(w - 1, max(0, int(u * w)))] >= OPAQUE
            area += float(np.linalg.norm(np.cross(half[1] - half[0], half[2] - half[0])) / 2) * on / len(parts)
        f = files.setdefault((p["parent"], p["ref"]), {"sub": p["sub"], "title": _title(find_file(p["sub"])), "polys": 0,
                                                       "nested": 0, "area": 0.0})
        if area >= LEAST:
            held.append({**p, "area": area})
            f["polys" if p["direct"] else "nested"] += 1
            f["area"] += area
    files = [f for f in files.values() if f["polys"] or f["nested"]]
    # one subfile referred to twice (a mirrored half) is one file to change
    merged: dict = {}
    for f in files:
        m = merged.setdefault(f["sub"].lower(), {**f, "polys": 0, "nested": 0, "area": 0.0})
        for key in ("polys", "nested", "area"):
            m[key] += f[key]
    return {"area": float(sum(p["area"] for p in held)), "polys": held, "files": list(merged.values())}


def _title(path: str | None) -> str:
    first = next((l for l in read_text(path).splitlines() if l.strip()), "") if path else ""
    return first[1:].strip() if first.startswith("0") else first.strip()


def _history(author: str, text: str) -> str:
    """A !HISTORY line by `author` ("Name [user]", "[user]" or a name), or "" when there is none."""
    m = re.search(r"\[[^\]]+\]", author or "")
    who = m.group(0) if m else "{" + author.strip() + "}" if (author or "").strip() else ""
    return f"0 !HISTORY {datetime.date.today().isoformat()} {who} {text}" if who else ""


def _with_history(lines: list[str], entry: str) -> list[str]:
    """lines with the history entry after the last one there; with none, as the header's last line
    (after a blank one), before the file's first line that draws anything."""
    if not entry:
        return lines
    last = max((i for i, l in enumerate(lines) if l.strip().upper().startswith("0 !HISTORY")), default=None)
    if last is not None:
        return lines[:last + 1] + [entry] + lines[last + 1:]
    body = next((i for i, l in enumerate(lines) if l.split()[:1] and l.split()[0] in "12345"), len(lines))
    head = max((i for i, l in enumerate(lines[:body]) if re.match(r"0\s+(!|BFC\b|Name:|Author:)", l.strip(), re.I)), default=None)
    if head is None:
        return lines
    return lines[:head + 1] + ["", entry] + lines[head + 1:]


def adapted(spec, image: str, author: str = "") -> dict | None:
    """The part's subfiles written again so the print of `image` fits its patternable ones: each
    polygon held_back found in a subfile without patternable surfaces moves to the patternable
    subfile its parent refers to the same way that it touches (shares a corner with; through other
    moved polygons too). {"files": {name as referred to: text}, "moved": [{sub, to, line, area}],
    "left": [{sub, line, why}]}; None when nothing is held back."""
    h = held_back(spec, image)
    if not h or not h["polys"]:
        return None
    faces = tuple(f.lower() for f, _ in spec.faces)
    key = lambda p: tuple(np.round(p, 3))
    left, moved, by_sub = [], [], {}
    for p in h["polys"]:
        if not p["direct"]:
            left.append({"sub": p["sub"], "line": p["line"], "why": f"it is in {os.path.basename(p['path'])}, which the subfile refers to"})
            continue
        by_sub.setdefault((p["path"], p["parent"]), {"sub": p["sub"], "refs": set(), "lines": {}})
        d = by_sub[(p["path"], p["parent"])]
        d["refs"].add(p["ref"])
        d["lines"][p["line"]] = d["lines"].get(p["line"], 0.0) + p["area"]
    edits: dict[str, dict] = {}  # file path -> {"name", "drop": {line}, "add": [text lines]}
    for (path, parent), d in by_sub.items():
        _, pitems = _items(parent)
        mine = [it for it in pitems if it[0] in d["refs"]]
        # the patternable subfiles the parent refers to exactly as it does to this one
        beside = {}
        for _no, kind, _c, data, sub, inv in pitems:
            if kind != 1 or not re.match(r"s[\\/]", sub, re.I):
                continue
            sp = find_file(sub)
            if sp and sp != path and not unpatternable(sp, faces) and any(np.allclose(data, m[3]) and inv == m[5] for m in mine):
                beside[sp] = sub
        swind, sitems = _items(path)
        src = {no: data for no, kind, _c, data, _s, _i in sitems if kind in (3, 4)}
        text = read_text(path).splitlines()
        corners = {sp: {key(q) for _no, kind, _c, data, _s, _i in _items(sp)[1] if kind in (3, 4) for q in data} for sp in beside}
        todo, went = dict(d["lines"]), {}
        while todo:  # the polygon sharing the most corners with a patternable subfile first (an edge: two)
            n, no, sp = max(((sum(key(q) in corners[sp] for q in src[no]), no, sp) for no in todo for sp in beside),
                            key=lambda x: x[0], default=(0, None, None))
            if not n:
                break
            corners[sp] |= {key(q) for q in src[no]}
            went[no] = sp
            moved.append({"sub": d["sub"], "to": beside[sp], "line": no, "area": todo.pop(no)})
        for no in todo:
            left.append({"sub": d["sub"], "line": no, "why": "no patternable subfile beside it touches it" if beside
                         else "its parent refers to no patternable subfile the same way"})
        if not went:
            continue
        edits.setdefault(path, {"name": d["sub"], "drop": set(), "add": []})["drop"] |= set(went)
        for no, sp in went.items():
            t = text[no].split()
            n = int(t[0])
            pts = [t[2 + 3 * i:5 + 3 * i] for i in range(n)]
            if _items(sp)[0] != swind:  # the other file winds the other way
                pts = pts[::-1]
            edits.setdefault(sp, {"name": beside[sp], "drop": set(), "add": []})["add"].append(
                " ".join(t[:2] + [x for q in pts for x in q]))
    files = {}
    for path, e in edits.items():
        raw = read_text(path)
        nl = "\r\n" if "\r\n" in raw else "\n"
        lines = [l for i, l in enumerate(raw.splitlines()) if i not in e["drop"]]
        while lines and not lines[-1].strip():
            lines.pop()
        lines += e["add"]
        note = "Faces moved to the patternable area beside it, for a print that reaches them" if e["drop"] \
            else "Patternable area extended with faces a print reaches"
        files[e["name"]] = nl.join(_with_history(lines, _history(author, note))) + nl
    return {"files": files, "moved": moved, "left": left}
