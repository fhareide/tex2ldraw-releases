"""Command line:
    tex2ldraw input.png -o out.dat --tile 2x1 --base s\3069bs01.dat
    tex2ldraw front.png --surface torso-front --back back.png -o 973pX.dat
    tex2ldraw builder-app/stickers/6480908/107614_2.png      (a sticker: 6480908b.dat)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .ldraw_out import FacePlacement, PartHeader, face_lines, write_dat, write_part
from . import config, lego_parts, plain, stickers, symmetry
from .pipeline import Options, convert
from .prims import RESOLUTIONS
from .score import color_error, mesh_check, render
from .surfaces import PART_TITLES, PROJECTIONS, SURFACES, base_lines, head_lines, part_for_surface, surface_for


def _size(s: str) -> tuple[float, float]:
    a, b = s.lower().split("x")
    return float(a), float(b)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tex2ldraw", description=__doc__)
    ap.add_argument("image")
    ap.add_argument("-o", "--output", help="output .dat (default: next to the image)")
    face = ap.add_mutually_exclusive_group()
    face.add_argument("--tile", type=_size, metavar="XxZ", help="tile top face in studs, e.g. 2x1 for 3069b")
    face.add_argument("--front", type=_size, metavar="WxH",
                      help="vertical front face size in LDU at --front-z, e.g. 40x24")
    face.add_argument("--surface", choices=sorted(SURFACES),
                      help="curved/outlined minifig surface; writes the full part with its base")
    face.add_argument("--sticker", action="store_true",
                      help="the image is a sticker from a fetched sticker sheet (the default for those): "
                           "writes the flat sticker in its shape")
    ap.add_argument("--no-formed", action="store_true",
                    help="stickers: no formed copies (c01) where LEGO bends the sticker to its part")
    ap.add_argument("--no-backs", action="store_true",
                    help="stickers: draw their own 0.25 LDU body, not LDraw's sticker back subparts "
                         "(s/stickerback*.dat, s/<part>bNN.dat)")
    ap.add_argument("--no-shortcuts", action="store_true",
                    help="stickers: no shortcuts (<part>dNN.dat, the part with its stickers)")
    ap.add_argument("--back", help="with --surface: texture for the opposite side, written into the same part")
    ap.add_argument("--also", action="append", default=[], metavar="SURFACE=PNG",
                    help="with --surface: another printed face of the same part, e.g. legleft-side=side.png")
    ap.add_argument("--projection", choices=PROJECTIONS, default="lego",
                    help="with --surface: lego (the original projection, default), classic, or geomdump (refit live from the original geom)")
    ap.add_argument("--front-z", type=float, default=-10.0)
    ap.add_argument("--front-top", type=float, default=0.0, help="y of the top edge of a --front face")
    ap.add_argument("--base", help=r"subfile line to include, e.g. s\3069bs01.dat")
    ap.add_argument("--main-color", type=int,
                    help="opaque pixels of this LDraw code are written as 16 (transparent pixels always are)")
    ap.add_argument("--part-color", type=int, default=15, help="colour used for 16 in the preview and score")
    ap.add_argument("--palette", help="comma-separated LDraw codes to snap to (skips clustering)")
    ap.add_argument("--keep", help="comma-separated LDraw codes the result must have (e.g. 71 for a light grey)")
    ap.add_argument("--drop", help="comma-separated LDraw codes to leave out; their pixels take the next nearest")
    ap.add_argument("--split", action="append", default=[], metavar="R,G,B",
                    help="give the colour nearest this source RGB its own slot, beyond --colors (repeatable)")
    ap.add_argument("--colors", type=int, default=0, help="exact number of colours to use; 0 = let the colour tree decide")
    ap.add_argument("--size", type=int, default=800, help="working resolution, long side px")
    ap.add_argument("--tol", type=float, default=1.05, help="outline tolerance in source px (the UI's Detail 30%%)")
    ap.add_argument("--corner", type=float, default=75.0, help="corner sharpness: sharper turns than this stay crisp (degrees)")
    ap.add_argument("--min-area", type=float, default=6.0, help="drop specks smaller than this (source px^2)")
    ap.add_argument("--edge-cut", type=float, default=0.0,
                    help="cut areas off the image edge where they meet it only along less than this (source px); 0 = off")
    ap.add_argument("--smooth", type=float, default=1.0)
    ap.add_argument("--no-quads", action="store_true")
    ap.add_argument("--triangulation", choices=("fewest", "beautify"), default="fewest",
                    help="fewest: constrained Delaunay on the outline points (round areas become fans "
                         "of thin triangles); beautify: as few inner points as that takes, merged "
                         "(a disc becomes a fan from its centre), about as many faces")
    ap.add_argument("--prims", action="store_true",
                    help="write round shapes as disc / ring primitives (4-4disc, 4-4ringN) where they fit")
    ap.add_argument("--prim-segments", choices=RESOLUTIONS, default="16/48",
                    help="with --prims: primitive resolution. 16/48 (default) and 8/16 pick the smaller "
                         "set unless its edges would show on a big shape; 8, 16 or 48 use only that set "
                         "(p\\8, p, p\\48)")
    ap.add_argument("--symmetry", action="store_true",
                    help="heads, torsos and flat tiles: write the print's symmetric part as a half in a "
                         "subpart (s\\<name>s01.dat) drawn twice, once mirrored; what is not symmetric "
                         "stays in the part")
    ap.add_argument("--sym-min", type=float, default=0.8,
                    help="with --symmetry: a region is made symmetric when this share of it has a "
                         "mirror counterpart (lower forces more)")
    ap.add_argument("--cond-lines", action="store_true",
                    help="with --surface: add type 5 lines where the print follows a curve (LDraw's printed "
                         "parts have only those of the plain part under the print)")
    ap.add_argument("--no-cond-lines", action="store_true", help=argparse.SUPPRESS)  # the default now
    ap.add_argument("--denoise", action="store_true", help="for JPEG-damaged inputs")
    ap.add_argument("--upscale", nargs="?", const="learned", default="", choices=["fast", "learned"],
                    help="make a small print larger first: fast (a sharp resize, under a second) or learned "
                         "(the default when given alone; a prototype, slow, small prints only)")
    ap.add_argument("--text", action="store_true",
                    help="recognise words and redraw them from font outlines (upright text; not with --symmetry)")
    ap.add_argument("--text-font", default="", metavar="NAME",
                    help="with --text: the font, e.g. \"Arial Black\" (default: the installed one that fits best)")
    ap.add_argument("--offset", default="0,0", metavar="X,Y",
                    help="move the pattern by X,Y percent of the texture size (right, down)")
    ap.add_argument("--scale", default=None, metavar="S[,SY]",
                    help="pattern size in percent (default 97, stickers 100); below 100 adds a margin. "
                         "S,SY scales width and height separately")
    ap.add_argument("--ldconfig")
    ap.add_argument("--title")
    ap.add_argument("--author", default="")
    ap.add_argument("--digits", type=int, choices=range(1, 7), metavar="N",
                    help="decimal places of the written coordinates (default: the UI's setting, 3 unless changed)")
    ap.add_argument("--preview", help="write a PNG render of the result")
    ap.add_argument("--json", action="store_true", help="print stats as JSON")
    return ap


def run(a: argparse.Namespace) -> dict:
    """Convert one image as described by parsed arguments; returns stats."""
    if a.digits is not None:
        config.override("digits", a.digits)
    sticker = None
    if a.sticker or not (a.tile or a.front or a.surface):
        sticker = stickers.find(a.image)
        if a.sticker and sticker is None:
            raise SystemExit(f"{a.image} is not a sticker of a fetched sticker sheet (no sheet.json next to it)")
    if a.scale is None:
        a.scale = "100" if sticker else "97"
    opt = Options(colors=a.colors, target_size=a.size, tol=a.tol, min_area=a.min_area, edge_cut=a.edge_cut,
                  smooth=a.smooth, quads=not a.no_quads, triangulation=a.triangulation, denoise=a.denoise, upscale=a.upscale, ldconfig=a.ldconfig,
                  text=a.text, text_font=a.text_font,
                  primitives=a.prims, prim_segments=a.prim_segments, symmetry=a.symmetry, sym_min=a.sym_min,
                  palette=[int(x) for x in a.palette.split(",")] if a.palette else None,
                  keep=[int(x) for x in a.keep.split(",")] if a.keep else [],
                  drop=[int(x) for x in a.drop.split(",")] if a.drop else [],
                  split=[tuple(int(v) for v in s.split(",")) for s in a.split],
                  corner_angle=a.corner, offset_x=float(a.offset.split(",")[0]), offset_y=float(a.offset.split(",")[1]),
                  scale=float(str(a.scale).split(",")[0]),
                  scale_y=float(str(a.scale).split(",")[1]) if "," in str(a.scale) else None)
    t0 = time.time()
    if a.surface:
        return _run_surface(a, opt, t0)
    if sticker:
        return _run_sticker(a, opt, sticker, t0)
    res = convert(a.image, opt)
    h, w = res.quant.source_rgb.shape[:2]
    if a.front:
        place = FacePlacement.front(a.front[0], a.front[1], a.front_z, a.front_top)
    else:
        sx, sz = a.tile if a.tile else (round(w / h, 3) if w >= h else 1.0, 1.0 if w >= h else round(h / w, 3))
        place = FacePlacement.tile_top(sx, sz)

    out = a.output or os.path.splitext(a.image)[0] + ".dat"
    name = os.path.basename(out)
    title = a.title or f"Pattern from {os.path.basename(a.image)}"
    sub_lines, par_lines = symmetry.side_lines(res, symmetry.flat_mapper(res, place), a.main_color, res.prims)
    also = []
    if sub_lines:
        base = [f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 {a.base}"] if a.base else None
        text, _, sub = symmetry.part_files([("Pattern", sub_lines)], [("Pattern", par_lines)] if par_lines else [],
                                           base, name=name, header=PartHeader(author=a.author), title=title,
                                           cond_lines=False, out_dir=os.path.dirname(os.path.abspath(out)))
        symmetry.write_files(os.path.dirname(os.path.abspath(out)), [(name, text), (sub["name"], sub["text"])])
        also.append(sub["name"])
    else:
        write_dat(out, res.faces, place, res.work_w, res.work_h, title=title, name=name,
                  author=a.author, main_color=a.main_color, base_subfile=a.base, prims=res.prims)

    part = a.main_color if a.main_color is not None else a.part_color
    main_rgb = res.colors[part].rgb if part in res.colors else (255, 255, 255)
    rendered = render(res.faces, res.colors, res.work_w, res.work_h, w, h, main_rgb)
    stats = {"output": out, "seconds": round(time.time() - t0, 2), "colors": res.codes_used,
             "fallback_regions": res.fallback_regions, "prims": len(res.prims),
             **mesh_check(res.faces, res.work_w, res.work_h),
             **color_error(rendered, res.quant.source_rgb, res.quant.source_alpha, main_rgb)}
    if res.symmetry:
        stats["symmetry"] = res.symmetry.summary()
        stats["also"] = also
    if a.text:
        stats["text"] = res.text
    if a.preview:
        Image.fromarray(rendered).save(a.preview)
    return stats


def _run_sticker(a: argparse.Namespace, opt: Options, info: stickers.StickerInfo, t0: float) -> dict:
    w, h = Image.open(a.image).size
    res = convert(a.image, opt, stickers.surface(info, w, h, backs=not a.no_backs))
    out = a.output or os.path.join(os.path.dirname(a.image), info.name)
    text, n = stickers.part_text(res.faces, res.surface, info, title=a.title or "", name=os.path.basename(out),
                                 author=a.author, main_color=a.main_color, prims=res.prims)
    with open(out, "w", encoding="utf-8", newline="\r\n") as f:
        f.write(text)
    main = a.main_color if a.main_color is not None else a.part_color
    main_rgb = res.colors[main].rgb if main in res.colors else (255, 255, 255)
    rendered = render(res.faces, res.colors, res.work_w, res.work_h, w, h, main_rgb)
    if a.preview:
        Image.fromarray(rendered).save(a.preview)
    domain = Polygon(res.surface.cells[0].poly).buffer(0)
    stats = {"output": out, "seconds": round(time.time() - t0, 2), "faces": n, "colors": res.codes_used,
             "fallback_regions": res.fallback_regions, "prims": len(res.prims),
             **mesh_check(res.faces, res.work_w, res.work_h, domain=domain),
             **color_error(rendered, res.quant.source_rgb, res.quant.source_alpha, main_rgb)}
    # formed stickers and shortcuts next to it
    folder = os.path.dirname(os.path.abspath(out))
    extras = stickers.extra_parts(info, lambda s: convert(a.image, opt, s), (w, h),
                                  others=stickers.sheet_textures(os.path.dirname(info.folder)), out_dir=folder,
                                  name=os.path.basename(out), formed=not a.no_formed,
                                  with_shortcuts=not a.no_shortcuts, backs=not a.no_backs, title=a.title or "", author=a.author,
                                  main_color=a.main_color)
    for x in extras:
        if "text" in x:
            with open(os.path.join(folder, x["name"]), "w", encoding="utf-8", newline="\r\n") as f:
                f.write(x["text"])
    stats["also"] = [x["name"] + (f" (needs {', '.join(x['needs'])})" if x.get("needs") else "")
                     for x in extras if "text" in x]
    stats["not_made"] = [f"{x['kind']}: {x['error']}" for x in extras if "error" in x]
    stats["backs"] = [f"{os.path.basename(out)}: {res.surface.extra.get('back', '')}"] + [
        f"{x['name']}: {x['back']}" for x in extras if x.get("back")]
    return stats


def _run_surface(a: argparse.Namespace, opt: Options, t0: float) -> dict:
    kind, side = a.surface.split("-")
    part = part_for_surface(a.surface)
    jobs = [(a.image, a.surface)]
    if a.back:
        jobs.append((a.back, f"{kind}-{'back' if side == 'front' else 'front'}"))
    for extra in a.also:
        surf, img = extra.split("=", 1)
        if part_for_surface(surf) != part:
            raise SystemExit(f"--also {surf} is not a face of {part}")
        jobs.append((img, surf))
    groups, sub_groups, stats, drop = [], [], {}, []
    main = a.main_color if a.main_color is not None else a.part_color
    for i, (img, surf) in enumerate(jobs):
        res = convert(img, opt, surface_for(surf, img, projection=a.projection, together=len(jobs) > 1))
        cells = res.surface.cells
        label = surf.split("-")[1].capitalize() + f" pattern from {os.path.basename(img)}"
        if res.symmetry:
            sub, fl = symmetry.side_lines(res, lambda p, c: cells[c].map(p), a.main_color)
            if sub:
                sub_groups.append((label, sub))
        else:
            keep, extra, gone = lego_parts.collapse_plain(res.faces, res.surface, a.main_color)
            drop += gone
            keep, prim_lines = plain.collapse(keep, res.surface, a.main_color)
            extra = prim_lines + extra
            fl = face_lines(keep, lambda p, c: cells[c].map(p), main_color=a.main_color, prims=res.prims) + extra
        if fl:
            groups.append((label, fl))
        domain = unary_union([Polygon(c.poly).buffer(0) for c in cells])
        h, w = res.quant.source_rgb.shape[:2]
        main_rgb = res.colors[main].rgb if main in res.colors else (255, 255, 255)
        rendered = render(res.faces, res.colors, res.work_w, res.work_h, w, h, main_rgb)
        st = {**mesh_check(res.faces, res.work_w, res.work_h, domain=domain),
              **color_error(rendered, res.quant.source_rgb, res.quant.source_alpha, main_rgb),
              "colors": res.codes_used, "fallback_regions": res.fallback_regions, "prims": len(res.prims),
              "mapping": res.surface.mapping}
        if res.symmetry:
            st["symmetry"] = res.symmetry.summary()
        if a.preview:
            root, ext = os.path.splitext(a.preview)
            Image.fromarray(rendered).save(a.preview if i == 0 else f"{root}_{surf.split('-')[1]}{ext}")
        if i == 0:
            stats.update(st)
        else:
            stats.update({f"{surf.split('-')[1]}_{k}": v for k, v in st.items()})
    out = a.output or os.path.splitext(a.image)[0] + ".dat"
    sides = {s.split("-")[1] for _, s in jobs}
    title = a.title or f"{PART_TITLES.get(part, part)} with Pattern"
    base = lego_parts.without(base_lines(part, sides), drop)
    if part == "3626c" and not a.cond_lines:
        base += head_lines(sides, base + [l for _, fl in groups for l in fl], [l for _, fl in sub_groups for l in fl])
    if sub_groups:
        text, _, sub = symmetry.part_files(sub_groups, groups, base, name=os.path.basename(out),
                                           header=PartHeader(author=a.author), title=title,
                                           cond_lines=a.cond_lines and not a.no_cond_lines, out_dir=os.path.dirname(os.path.abspath(out)))
        symmetry.write_files(os.path.dirname(os.path.abspath(out)),
                             [(os.path.basename(out), text), (sub["name"], sub["text"])])
        stats["also"] = [sub["name"]]
    else:
        write_part(out, groups, title=title, name=os.path.basename(out),
                   author=a.author, base_lines=base, cond_lines=a.cond_lines and not a.no_cond_lines)
    return {"output": out, "seconds": round(time.time() - t0, 2), **stats}


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    stats = run(a)
    if a.json:
        print(json.dumps(stats))
    else:
        for k, v in stats.items():
            print(f"{k:>17}: {round(v, 3) if isinstance(v, float) else v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
