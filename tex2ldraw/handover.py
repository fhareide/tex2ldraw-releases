"""Hand one LEGO element over to LDraw Part Studio: its geometry and what is known about it.

LDraw Part Studio (a separate editor) builds the LDraw part itself: colour regions,
subparts, primitives, edge lines and the header of the plain (base) part. Prints stay in
tex2ldraw. This module only fetches and describes:

    <out>/<name>.obj        the mould in LDU and LDraw axes, faces counter-clockwise seen from
                            outside, one object per colour region of the mould (Shell,
                            Exp_ColorChange_1, ...) with "usemtl ldraw_<code>" for its colour;
                            decoration layers (VME_...) and generated studs as objects of their own
    <out>/<name>.json       the element: numbers, names, colours per region, decorations,
                            sets, and which LDraw part it already is (if any)

Run it as `tex2ldraw-cli export ...` (see cli_tool.py).
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass

import numpy as np

FORMAT = 1  # bumped when the files change in a way Part Studio must know about


@dataclass
class Region:
    obj: str
    lego_colour: str | None
    ldraw_colour: int | None
    triangles: int


def _lego_ids(material: str) -> list[str]:
    """"1:0,5:0,192:0" -> ["1", "5", "192"]: one LEGO colour per region (Shell first)."""
    return [m.split(":")[0].strip() for m in (material or "").split(",") if m.strip()]


def find_element(key: str):
    """An element from the index by element id (or its index key), else None."""
    from .builder_app import indexed_elements
    els = indexed_elements()
    ie = els.get(key)
    if ie is None:
        ie = next((x for x in els.values() if x.el.element == key), None)
    return ie


def _mesh(objs: dict, ids: list[str], lego: dict, mould: str) -> tuple[list[str], list[Region]]:
    """The OBJ's lines and its regions, coloured with ids (one LEGO colour per region)."""
    names = [k for k, m in objs.items() if len(m.tris)]
    shells = [k for k in names if not k.startswith("VME_") and k != "Studs"]
    regions: list[Region] = []
    lines = [f"# tex2ldraw handover {FORMAT}: mould {mould} in LDU, LDraw axes"]
    nv = 0
    for k in names:
        tris = np.asarray(objs[k].tris, float).reshape(-1, 3, 3)
        lid = ldc = None
        if k in shells:
            i = shells.index(k)
            lid = ids[i] if i < len(ids) else (ids[0] if len(ids) == 1 else None)
            ldc = lego.get(lid) if lid else None
        elif k == "Studs" and ids:
            lid = ids[0]
            ldc = lego.get(lid)
        regions.append(Region(k, lid, ldc, len(tris)))
        lines.append(f"o {k}")
        lines.append(f"usemtl ldraw_{ldc if ldc is not None else 16}")
        for t in tris:
            lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in t]
        # LEGO's triangles run clockwise in LDraw's frame (see plain_part.build): turned round
        lines += [f"f {nv + 3 * j + 3} {nv + 3 * j + 2} {nv + 3 * j + 1}" for j in range(len(tris))]
        nv += 3 * len(tris)
    return lines, regions


def mould_obj(stem: str, name: str = "", out_dir: str | None = None) -> str:
    """Write the OBJ of a mould that is on this computer already, for Part Studio to make the
    plain part from (it names the part after the file). Its path."""
    from .geomdump import load_obj, obj_path
    path = obj_path(stem) if stem and stem == os.path.basename(stem) else None
    if path is None:
        raise FileNotFoundError(f"There is no LEGO mesh of {stem or 'this part'} on this computer")
    lines, _ = _mesh(load_obj(path), [], {}, stem)
    out_dir = out_dir or os.path.join(tempfile.gettempdir(), "tex2ldraw-partstudio")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, (re.sub(r"[^A-Za-z0-9_-]", "", name) or stem) + ".obj")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return out


def export(out_dir: str, design: str | None = None, revision: str = "", element: str | None = None,
           materials: str = "", studs: bool = True, overwrite: bool = False) -> dict:
    """Write <name>.obj and <name>.json into out_dir; returns the JSON.

    By element id: its first part's mould and colours. By design: the mould, coloured with
    materials ("1:0,5:0" one LEGO colour per region) when given."""
    from . import builder_app, colors
    from .geomdump import load_obj, obj_path

    el = None
    sets: dict[str, int] = {}
    if element:
        ie = find_element(element)
        if ie is None:
            raise LookupError(f"Element {element} is not in the index (search or crawl its set first)")
        el, sets = ie.el, dict(ie.sets)
        part = el.parts[0] if el.parts else None
        design = part.design if part else el.design
        revision = revision or (part.revision if part else el.revision)
        materials = materials or (part.material if part else "")
    if not design:
        raise ValueError("Give an element id or a design")

    brick = builder_app.import_brick(design, revision, overwrite, studs)
    path = obj_path(design)
    if path is None:
        raise FileNotFoundError(f"No OBJ was written for mould {design}")
    objs = load_obj(path)

    lego = colors.lego_colors()
    ids = _lego_ids(materials)
    if el and len(ids) < 2:  # the index keeps one colour; the set model has one per region
        per = builder_app.texture_materials()
        for p in el.parts:
            for t, _, _ in p.decoration:
                if len(per.get(t, ())) > len(ids):
                    ids = list(per[t])
    lines, regions = _mesh(objs, ids, lego, f"{design};{brick.get('revision', revision)}")

    cat = builder_app.catalog()
    info = cat.elements.get(el.element, {}) if el and el.element else {}
    rb = info.get("part")
    meta = {
        "format": FORMAT,
        "element": el.element if el else None,
        "design": design,
        "revision": brick.get("revision", revision),
        "name": info.get("name") or brick.get("name") or "",
        "colour_name": info.get("color"),
        "rebrickable": rb,
        "materials": ",".join(ids) if ids else materials,
        "regions": [r.__dict__ for r in regions],
        "decorations": [{"part": p.design, "texture": t, "revision": r, "surface": s}
                        for p in (el.parts if el else []) for t, r, s in p.decoration],
        "decoration": el.decoration if el else "",
        "sets": sets,
        "studs": brick.get("studs", 0),
        "ldraw_part": _ldraw_part(design),
                "source": "LEGO Building Instructions",
    }
    if meta["ldraw_part"]:  # where the OBJ sits on the library's part: p -> R p + t
        try:
            from .geomdump import part_fit
            R, t, res = part_fit(design, meta["ldraw_part"] + ".dat", root=builder_app.geomdump_dir())
            meta["ldraw_fit"] = {"R": np.asarray(R).tolist(), "t": np.asarray(t).tolist(), "residual": float(res)}
        except Exception as e:
            meta["ldraw_fit"] = {"error": f"{type(e).__name__}: {e}"}
    os.makedirs(out_dir, exist_ok=True)
    stem = el.element if el and el.element else design
    with open(os.path.join(out_dir, f"{stem}.obj"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, f"{stem}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1)
    meta["files"] = {"obj": os.path.join(out_dir, f"{stem}.obj"), "json": os.path.join(out_dir, f"{stem}.json")}
    return meta


def _ldraw_part(design: str) -> str | None:
    """The LDraw part this mould already is, if any (the same test the part search uses)."""
    try:
        from .autoparts import ldraw_candidates
        found = ldraw_candidates(design)
        return found[0] if found else None
    except Exception:
        return None
