"""A part LDraw lacks, written plain from its original geometry (releases issue #43).

The Parts mode of the app: the mesh LEGO's files give (autoparts.fit_original) cleaned up
(mesh_tools: corners welded, reduced within a distance), with edge and conditional lines as
Edger2 adds them, as one part or a part with a subpart per colour region (OBJ object), ready
to finish as an LDraw part.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import mesh_tools
from .ldraw_out import EdgeAngles, PartHeader, edge_lines, join_quads, mesh_check, part_text, resolve_digits, _fmt


@dataclass
class Settings:
    """weld: corners closer than this (LDU) are one. error: how far (LDU) reducing may move the
    surface, 0 for none. keep: the share of triangles reducing leaves at least. hard: edges
    sharper than this (degrees) are held while reducing. quads: flat pairs of triangles as quads.
    subparts: a subpart per colour region. angles: the edge and conditional lines."""
    weld: float = 0.001
    error: float = 0.0
    keep: float = 0.0
    hard: float = 30.0
    quads: bool = True
    subparts: bool = True
    angles: EdgeAngles = field(default_factory=EdgeAngles)

    @classmethod
    def of(cls, d: dict | None) -> "Settings":
        d, base, kw = d or {}, cls(), {}
        for k, lo, hi in (("weld", 0.0, 1.0), ("error", 0.0, 5.0), ("keep", 0.0, 1.0), ("hard", 0.0, 180.0)):
            try:
                kw[k] = min(max(float(d.get(k, getattr(base, k))), lo), hi)
            except (TypeError, ValueError):
                pass
        return cls(**kw, quads=bool(d.get("quads", base.quads)), subparts=bool(d.get("subparts", base.subparts)),
                   angles=EdgeAngles.of(d.get("edges")))


def parts() -> list[dict]:
    """The parts built from their original geometry so far (no LDraw part), from the fits
    cached in autoparts: [{stem, design, title, part}], by title."""
    import json
    import os
    from .autoparts import cache_dir
    out, seen = [], set()
    try:
        names = sorted(os.listdir(cache_dir()))
    except OSError:
        names = []
    for n in names:
        if not n.endswith(".json"):
            continue
        path = os.path.join(cache_dir(), n)
        try:
            st = os.stat(path)
            mark = (st.st_mtime_ns, st.st_size)
            if _SEEN.get(path, (None,))[0] != mark:  # read again only when the fit changed (they are big)
                with open(path, encoding="utf-8") as f:
                    c = json.load(f)
                c = c if isinstance(c, dict) else {}   # not a fit
                e, spec = c.get("entry") or {}, c.get("spec") or {}
                stem = spec.get("dump") or (c.get("key") or {}).get("stem")
                row = {"stem": stem, "design": spec.get("design"), "title": spec.get("title") or stem,
                       "part": spec.get("part") or stem} if e.get("original") and stem else None
                _SEEN[path] = (mark, row)
        except (OSError, ValueError):
            continue
        row = _SEEN[path][1]
        if row and row["stem"] not in seen:
            seen.add(row["stem"])
            out.append(dict(row))
    return sorted(out, key=lambda p: p["title"].lower())


_SEEN: dict = {}  # cached fit file -> ((mtime, size), its row or None): parts() reads each once


def mesh(stem: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(triangles (m, 3, 3), region per triangle, region names) of the OBJ's geometry: every
    object but the decoration layers (VME_...), each object a colour region."""
    from .geomdump import load_obj, obj_path
    path = obj_path(stem)
    if path is None:
        raise FileNotFoundError(f"No mesh of mould {stem} among the ones fetched from the Builder app or LDD")
    objs = load_obj(path)
    names = [k for k, m in objs.items() if not k.startswith("VME_") and len(m.tris)]
    tris = [objs[k].tris for k in names]
    region = [np.full(len(objs[k].tris), i) for i, k in enumerate(names)]
    if not tris:
        raise ValueError(f"The OBJ for {stem} has no geometry")
    return np.concatenate(tris).reshape(-1, 3, 3), np.concatenate(region), names


@dataclass
class Built:
    name: str
    text: str
    subfiles: list[tuple[str, str]]
    stats: dict


def edge_edits(groups: list[list[str]], edges: list[list[str]], edits: list[dict], digits: int) -> int:
    """The edge-line edits (op "edge", {a, b, line}) made on edges (per group, in place): the
    lines on edge a-b taken out, and with line "edge" an edge line put there, in the group of a
    face with both corners. Returns how many found no corners in the faces."""
    pts = lambda line, k: np.array(line.split()[2:2 + 3 * k], float).reshape(k, 3)
    near = lambda p, q: np.linalg.norm(p - q) <= mesh_tools.FIND
    fmt = lambda p: " ".join(_fmt(x, digits) for x in p)
    mine = [e for e in edits or [] if e.get("op") == "edge"]
    if not mine:
        return 0
    faces = [(g, pts(line, int(line[0]))) for g, lines in enumerate(groups) for line in lines if line[:2] in ("3 ", "4 ")]
    missed = 0
    for e in mine:
        try:
            a, b = np.asarray(e["a"], float).reshape(3), np.asarray(e["b"], float).reshape(3)
        except (KeyError, TypeError, ValueError):
            missed += 1
            continue
        on = lambda P: any(near(p, a) for p in P) and any(near(p, b) for p in P)
        face = next(((g, P) for g, P in faces if on(P)), None)
        if face is None:
            missed += 1
            continue
        for lines in edges:
            lines[:] = [line for line in lines if not (line[:2] in ("2 ", "5 ") and on(pts(line, 2)))]
        if e.get("line") == "edge":  # at the corners as the face has them (the edit's places are rounded)
            g, P = face
            edges[g].append(f"2 24 {fmt(next(p for p in P if near(p, a)))} {fmt(next(p for p in P if near(p, b)))}")
    return missed


def build(stem: str, s: Settings, name: str | None = None, header: PartHeader | None = None,
          digits: int | None = None, title: str = "", edits: list[dict] | None = None) -> Built:
    """The part's files with the settings: (name, text), its subparts and what was done.
    stem: the OBJ's name in the original geom folder (its mould number). edits: changes by
    hand after the clean-up (mesh_tools.apply_edits, edge_edits)."""
    t0 = time.time()
    digits = resolve_digits(digits)
    tris, region, names = mesh(stem)
    V, F, R = mesh_tools.from_tris(tris, region, weld=max(s.weld, 1e-6))
    welded = len(F)
    if s.error > 0:
        V, F, R = mesh_tools.simplify(V, F, R, s.error, keep=s.keep, hard_angle=s.hard)
    V, F, R, missed = mesh_tools.apply_edits(V, F, R, edits or [])
    fmt = lambda p: " ".join(_fmt(x, digits) for x in p)
    regions = sorted(set(R.tolist()))
    # LEGO's triangles run clockwise in LDraw's frame: written the other way round, as lego_parts._plain does
    groups = [[f"3 16 {fmt(V[f[2]])} {fmt(V[f[1]])} {fmt(V[f[0]])}" for f, r in zip(F, R) if r == g] for g in regions]
    if not s.subparts:
        groups = [[line for g in groups for line in g]]
    if s.quads:
        groups = join_quads(groups)
    edges = edge_lines(groups, s.angles, digits=digits)
    missed += edge_edits(groups, edges, edits or [], digits)
    title = title or f"Mould {stem}"
    name = name or f"{stem}.dat"
    name += "" if name.lower().endswith(".dat") else ".dat"
    stem = name[:-4]
    h = header or PartHeader()
    subfiles, refs = [], []
    if s.subparts and len(groups) > 1:
        for n, (g, lines) in enumerate(zip(regions, groups), 1):
            sub = f"s\\{stem}s{n:02d}.dat"
            what = names[g] or "Shell"
            text, _ = part_text([], header=PartHeader(title=f"~{h.title or title} {what}", name=sub, author=h.author,
                                                      username=h.username, org="Unofficial_Subpart",
                                                      license=h.license),
                                base_lines=lines + edges[n - 1], cond_lines=False)
            subfiles.append((sub, text))
            refs.append(f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 {sub}")
        body = refs
    else:
        body = [line for g in groups for line in g] + [line for e in edges for line in e]
    from dataclasses import replace
    h = replace(h, title=h.title or title, name=h.name or name)
    text, _ = part_text([], header=h, base_lines=body, cond_lines=False)
    every = [line for g in groups for line in g] + [line for e in edges for line in e]
    check = mesh_check(every)
    stats = {"triangles_in": int(len(tris)), "welded": welded, "triangles": int(len(F)),
             "faces": sum(len(g) for g in groups), "quads": sum(line.startswith("4 ") for g in groups for line in g),
             "regions": len(regions), "edits": len(edits or []), "edits_missed": missed, "seconds": round(time.time() - t0, 2), **check}
    return Built(name, text, subfiles, stats)
