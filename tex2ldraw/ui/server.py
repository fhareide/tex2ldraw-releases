"""Local web UI:  python -m tex2ldraw.ui  [--textures DIR] [--port 8765] [--no-browser] [--window]

Serves one page plus a small JSON API. Colour clustering is cached per image
and colour settings, so moving detail sliders or changing colour overrides
only re-runs the meshing stage. Folders (LDraw library, textures, GeomDump,
output) come from the saved settings (config.py) and can be changed in the
page's settings dialog.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import base64
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import time
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .. import __version__, assembly, builder_app, config, errlog, flatparts, ldd, lego, net, plain, progress, project, rebrickable, revisions, stickers, symmetry
from ..batch import NAME_RE, TILES
from ..colors import NOT_IN_PRINTS, candidate_colors, lego_inks, load_ldconfig, srgb_to_lab
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..ldraw_lib import flatten_text, part_tree
from ..ldraw_out import FacePlacement, PartHeader, face_lines, flat_part_groups, part_text, close_cracks, drop_plain_corners, join_quads, merge_close_corners, snap_onto_edges, EdgeAngles, edge_lines, mesh_check
from ..pipeline import (EDGE_FILLS, Options, build_mesh, map_vectors, placed_frame, prepare_surface, quantize_image,
                        wants_placed)
from ..score import mesh_check
from ..upscale import mode as upscale_mode
from .. import text as text_mod
from .. import lego_parts, surfaces
from ..surfaces import CURVED_PARTS, PART_TITLES, base_lines, head_lines, part_for_surface, surface_for

STATIC = os.path.join(os.path.dirname(__file__), "static")


def _sticker(design) -> bool:
    """The texture list's group for a fetched sticker sheet ("sticker-6480908")."""
    return bool(design) and str(design).startswith("sticker-")


def _color_key(name: str) -> str:
    """A colour name as both Rebrickable ("Light Bluish Gray", "Trans-Clear") and LDConfig
    ("Light_Bluish_Grey", "Trans_Clear") spell it."""
    return " ".join(name.lower().replace("_", " ").replace("-", " ").replace("grey", "gray").split())


def _uv_groups(q: np.ndarray, gap: float = 8.0) -> list[np.ndarray]:
    """Triangles (n, 3, 2) in texture px grouped by lying near each other (bounding boxes within
    gap px, chained), so a crop can show each group up close."""
    lo, hi = q.min(1) - gap / 2, q.max(1) + gap / 2
    up = list(range(len(q)))

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    for i in range(len(q)):
        near = np.flatnonzero(np.all(lo[i] <= hi, 1) & np.all(lo <= hi[i], 1))
        for j in near:
            up[find(int(j))] = find(i)
    roots = [find(i) for i in range(len(q))]
    return [np.flatnonzero(np.asarray(roots) == r) for r in dict.fromkeys(roots)]


class App:
    def __init__(self, ldconfig: str | None = None):
        self.ldconfig = ldconfig
        self.upload_dir = tempfile.mkdtemp(prefix="tex2ldraw_")
        self.pick_folder = None  # set by window.run: (start, title) -> path, on the Tk thread
        self.start_mode = ""  # "review" (--review): the mode the first page served opens in
        self.start_search = ""  # --search: what the first page served searches for
        self.inbox: list = []  # requests from LDraw Part Studio for the page (api_inbox), taken by its poll
        self.raise_window = None  # set by window.run: bring the window to the front
        self._cache: OrderedDict = OrderedDict()
        self._ldu_cache: OrderedDict = OrderedDict()  # _ldu_map's maps of a curved part, by their key
        self._hints: OrderedDict = OrderedDict()  # _unroll_hint's answers, by print and surface
        self._lock = threading.Lock()
        self._jobs: dict = {}  # Builder app fetches running in the background, by id
        self._recent: set = set()  # the textures the last fetch or import brought, for the Library's filter
        self._fit_queue: list = []  # designs an import brought, fitted in the background (_fit_later)
        self._fit_worker = None
        self._fits_open = 0  # fits the user waits on: the background ones hold back meanwhile
        self._rows_gen = 0  # counts reloads, so the search text knows when the files changed
        self._meta, self._meta_key = {}, None  # file -> what the Library's search looks in
        self._lde_ready = False  # the elements dump that names LDD's prints has been read
        self.reload()
        from .. import autoparts
        autoparts.load_customs()
        flatparts.load_used()
        # read in the background: the LDraw part list for the override box, and the element
        # dump the LDD picker names its prints from (both take seconds on a cold start)
        from ..builder_app import lego_design_elements
        from ..ldraw_lib import search_parts
        threading.Thread(target=search_parts, args=("0",), daemon=True).start()
        threading.Thread(target=self._read_design_elements, args=(lego_design_elements,), daemon=True).start()
        # and the part index's look-ups: the Library's print names and the Builder part search
        # then which of the index's parts the LDraw library has: once, after that only what is new
        threading.Thread(target=self._warm_up_index, daemon=True).start()
        # and what a convert imports when it first needs it (the first print opened waited for it)
        threading.Thread(target=self._warm_up_imports, daemon=True).start()
        # the Parts mode's list reads every cached fit (big files) once: before it is asked for
        from ..plain_part import parts as plain_parts
        threading.Thread(target=plain_parts, daemon=True).start()
        self.project: project.Project | None = None
        self._cards: dict = {}  # project folder -> what its card on the home page shows (_card)
        project.singles()  # their list moves along when Settings names another folder
        self.moved = project.move_saved()  # said on the home page
        if project.last():  # reopen the project left open last time
            try:
                self.project = project.Project.open(project.last())
            except (OSError, ValueError):
                pass

    def _read_design_elements(self, lego_design_elements):
        lego_design_elements("0")
        self._lde_ready = True

    @staticmethod
    def _warm_up_imports():
        time.sleep(2)  # as _warm_up_index: after the page's first requests
        import scipy.ndimage  # noqa: F401  (regions, palette)
        import scipy.optimize  # noqa: F401  (palette: 0.4 s)

    @staticmethod
    def _warm_up_index():
        time.sleep(2)  # after the page's first requests (settings, project, Library), which need none of it
        builder_app.decoration_description("0")
        builder_app.decoration_words()
        builder_app.texture_elements()
        builder_app.search_moulds("")
        builder_app.set_words()
        try:
            n = builder_app.update_ldraw_parts()
            if n:
                print(f"LDraw library checked for {n} Builder app parts")
        except Exception as e:  # noqa: BLE001 - the lists then ask as they show, as before
            print(f"LDraw check of the part index failed: {e}")

    @staticmethod
    def _with_ldraw(items: list[dict]) -> list[dict]:
        """Each item's LDraw part when it is known already ("" for none); left out when not, for
        the list to ask about after it shows."""
        known = builder_app.ldraw_parts()
        for d in items:
            if d.get("part") in known:
                d["ldraw"] = known[d["part"]]
                if not d["ldraw"] and (near := rebrickable.near_part(d["part"])):
                    d["near"] = near
        return items

    def reload(self):
        """(Re)read the folders from the settings."""
        s = config.load()
        self.textures, self.out_dir = s["textures_dir"], s["out_dir"] or "out"
        try:
            self.colors = load_ldconfig(self.ldconfig)
        except FileNotFoundError:
            self.colors = {}
        self._color_by_name = {_color_key(c.name): c.code for c in self.colors.values()}
        # the textures folder, then the ones fetched from the Builder app and LDD (the folder wins on a clash)
        self._dirs = {}
        # stickers of fetched sticker sheets, each sheet in its own folder (with its sheet.json)
        # (older download folders first: the current one wins a name both have)
        self._stickers = {}
        for d in reversed(builder_app.stickers_dirs()):
            self._stickers.update(stickers.sheet_textures(d))
        from .. import autoparts
        self._dirs = self._texture_folders(
            {f: info.folder for f, info in self._stickers.items()},
            [autoparts.imported_dir(), *reversed(builder_app.textures_dirs()), *reversed(ldd.textures_dirs()),
             self.textures])
        self._files = sorted(self._dirs)
        # each file's lower-case name, name match and design, read once for the list's searches
        self._rows = []
        # (a print of another revision of its mould's mesh has a design of its own: revisions.py)
        for f in self._files:
            m = NAME_RE.match(f)
            self._rows.append((f, f.lower(), m, revisions.design_for(f)[0] if m
                               else self._stickers[f].design if f in self._stickers else None))
        self._rows_gen += 1
        # (decoration, index, design, face) -> file, to find the other side of a torso/head
        self._by_key = {}
        self._faces: dict = {}  # design -> {face: an example texture}, for parts fitted on first use
        self._decos: dict = {}  # decoration -> {design the textures name: [files]}, for the part search
        for f, _low, m, design in self._rows:
            if m:
                d, i, g, face = m.groups()
                self._by_key[(d, i, g, face.capitalize())] = f
                self._faces.setdefault(design, {}).setdefault(face.capitalize(), f)
                self._decos.setdefault(d, {}).setdefault(g, []).append(f)
        with self._lock:
            self._cache.clear()
        # Rebrickable part names for the list, fetched in the background when connected
        rebrickable.prefetch_async([d for d in self._faces if self._auto(d)])

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _texture_folders(stickers: dict[str, str], folders: list) -> dict[str, str]:
        """File name -> the folder it is read from: every .png of the folders, a later folder
        winning a name two have, and the stickers of fetched sheets (name -> its sheet's folder)
        over them all. A sticker is listed and built as a sticker, from its sheet (stickers.find):
        an image of the same name elsewhere, such as the sticker's own picture imported for a
        custom part, must not take its place (it gave "not a sticker of a fetched sheet")."""
        out = {}
        for d in folders:
            if d and os.path.isdir(d):
                out.update({f: d for f in os.listdir(d) if f.lower().endswith(".png")})
        out.update(stickers)
        return out

    def image_path(self, ref: str) -> str:
        if ref.startswith("upload:"):
            p = os.path.join(self.upload_dir, os.path.basename(ref[7:]))
        elif ref.startswith("up:"):  # a print as the Upscale setting makes it ("up:<fast|learned>:<print>")
            from .. import upscale
            how, _, rest = ref[3:].partition(":")
            return upscale.image(self.image_path(rest), how)
        elif ref.startswith("unroll:"):  # an unrolled layout's print (unroll.py)
            from .. import unroll
            p = os.path.join(unroll.cache_dir(), os.path.basename(ref[7:]))
        else:
            name = os.path.basename(ref)
            p = os.path.join(self._dirs.get(name, self.textures), name)
        if not os.path.isfile(p):
            raise FileNotFoundError(ref)
        return p

    def options(self, o: dict) -> Options:
        pal = o.get("palette") or None
        return Options(colors=int(o.get("colors", 0)), palette=[int(c) for c in pal] if pal else None,
                       keep=[int(c) for c in o.get("keep") or []],
                       drop=[int(c) for c in o.get("drop") or []],
                       split=[tuple(int(v) for v in rgb[:3]) for rgb in o.get("split") or []],
                       target_size=int(o.get("size", 800)), min_area=float(o.get("min_area", 6)),
                       edge_cut=float(o.get("edge_cut", 0)),
                       tol=float(o.get("tol", 0.5)), smooth=float(o.get("smooth", 1.0)),
                       corner_angle=float(o.get("corner_angle", 125)), quads=bool(o.get("quads", True)),
                       triangulation=str(o.get("triangulation") or "fewest"),
                       primitives=bool(o.get("prims", False)), prim_segments=str(o.get("prim_segments") or "16/48"),
                       symmetry=bool(o.get("symmetry", False)),
                       sym_fix=[(float(f["x"]), float(f["y"]), str(f["mode"])) for f in o.get("sym_fix") or []],
                       denoise=bool(o.get("denoise", False)), upscale=upscale_mode(o.get("upscale")),
                       text=bool(o.get("text", False)), text_font=str(o.get("text_font") or ""),
                       words=[(str(w["text"]), tuple(float(v) for v in w["box"][:4]), str(w.get("font") or ""))
                              for w in o.get("words") or []],
                       ldconfig=self.ldconfig,
                       remap={int(k): int(v) for k, v in (o.get("remap") or {}).items()},
                       offset_x=float(o.get("offset_x", 0)), offset_y=float(o.get("offset_y", 0)),
                       scale=float(o.get("scale", 100)),
                       scale_y=float(o["scale_y"]) if o.get("scale_y") is not None else None,
                       fill_frame=bool(o.get("fill_frame", False)),
                       edge_fill=o.get("edge_fill") if o.get("edge_fill") in EDGE_FILLS else "neighbour")

    def quant(self, path: str, opt: Options, pad=(0, 0, 0, 0), placed: bool = True):
        # Unplaced, the texture is quantised as it is: placement and padding don't change it.
        key = (path, os.path.getmtime(path), opt.colors, tuple(opt.palette or ()),
               tuple(opt.keep), tuple(opt.drop), tuple(opt.split), opt.target_size, opt.denoise, opt.upscale,
               (pad, opt.placement(), opt.fill_frame, opt.edge_fill) if placed else (bool(any(pad) and opt.fill_frame), pad))
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        q = quantize_image(path, opt, self.colors, pad, placed)
        with self._lock:
            self._cache[key] = q
            while len(self._cache) > 12:
                self._cache.popitem(last=False)
        return q

    @staticmethod
    def placement(part: dict) -> tuple[FacePlacement, str | None]:
        sx, sz = float(part.get("x", 2)), float(part.get("z", 1))
        return FacePlacement.tile_top(sx, sz), part.get("base") or None

    # -- API ---------------------------------------------------------------
    def api_fonts(self, _q):
        """The fonts to pick for letters: {fonts: what Auto tries, more: the other installed ones}."""
        text_mod.all_fonts(wait=True)
        return {"fonts": list(text_mod.installed()), "more": text_mod.other_fonts()}

    def api_colors(self, _q):
        cand = {c.code for c in candidate_colors(self.colors)} | set(NOT_IN_PRINTS)  # those only by hand
        return [{"code": c.code, "name": c.name.replace("_", " "), "hex": "#%02X%02X%02X" % c.rgb,
                 "finish": c.finish.lower(), "print": c.code in cand}
                for c in sorted(self.colors.values(), key=lambda c: c.code)]

    @staticmethod
    def _rev_label(part: str) -> str:
        """A part for the lists: "87610 (mesh revision L)" for the one of another mesh revision."""
        base = lego_parts.without_rev(part)
        return part if base == part else f"{base} (mesh revision {part[len(base) + 4:].upper()})"

    @staticmethod
    def _part_entry(d: str) -> dict:
        from .. import autoparts
        p, faces = CURVED_PARTS[d]
        custom = d.startswith("custom-")
        if d.startswith(flatparts.PREFIX):  # its texture is the whole face: no margin
            name = flatparts.real(p)
            return {"design": d, "part": name, "kind": next(iter(faces.values())).split("-")[0], "faces": list(faces),
                    "atlas": list(faces), "title": PART_TITLES[p], "custom": False, "slot": None, "fit": None, "mirror": False,
                    "label": f"Photo: {name} {PART_TITLES[p]}"}
        fit = autoparts.fit_report(d)
        # built from the original geometry: the LDraw library has no plain part to put the print on
        auto = " · autoconverted" if fit and fit["original"] and not custom else ""
        # faces printed on the plain objects: their texture is a UV atlas, placed as it is (no margin)
        from ..geomdump import object_name
        spec = lego_parts.BY_DESIGN.get(d)
        atlas = [f for f, o in (spec.faces if spec else ())
                 if all(autoparts.PLAIN_RE.match(object_name(k)) for k in o.split("+"))]
        return {"design": d, "part": lego_parts.real_part(p), "kind": next(iter(faces.values())).split("-")[0],
                "faces": list(faces), "atlas": atlas, "title": PART_TITLES.get(p, p), "custom": custom,
                "slot": assembly.slot_for_design(d), "fit": fit,
                "mirror": bool(spec and spec.dump),  # Mirror on part needs the part's own mesh (api_mirrorpx)
                "label": f"{'Custom: ' if custom else ''}{App._rev_label(p)} {PART_TITLES.get(p, p)} ({' + '.join(f.lower() for f in faces)}){auto}"}

    def api_siblings(self, q):
        """The Library's other textures of the same print as {image} (its decoration number:
        1047897_0, _1 and _2 are the hips and both legs of one pair of legs) that fill a minifig
        slot: {"items": [{name, design, face, slot}]}, for the Minifig and Legs views."""
        m = NAME_RE.match(q.get("image", [""])[0])
        if not m:
            return {"items": []}
        slots, out = {}, []
        for f, _low, mm, design in self._rows:
            if not mm or mm.group(1) != m.group(1) or f == m.group(0):
                continue
            if design not in slots:
                slots[design] = assembly.slot_for_design(design)
            if slots[design]:
                out.append({"name": f, "design": design, "face": mm.group(4), "slot": slots[design]})
        return {"items": out}

    def api_parts(self, _q):
        tiles = [{"design": d, "part": p, "x": x, "z": z, "base": b, "kind": "tile",
                  "label": f"{p} Tile {z} x {x}  ({b})"} for d, (p, x, z, b) in TILES.items()]
        return [self._part_entry(d) for d in CURVED_PARTS] + tiles

    @staticmethod
    def _auto(design, objs=None) -> bool:
        """Not supported yet, but its original geom OBJ exists: fitted when first opened.
        objs: an autoparts.ObjLookup, for the lists that ask this of every design."""
        from .. import autoparts
        return (bool(design) and not _sticker(design) and design not in TILES and design not in CURVED_PARTS
                and (objs.stem(design) if objs else autoparts.obj_stem(design)) is not None)

    @classmethod
    def _fetchable(cls, design, objs=None) -> bool:
        """A print of the Builder app's whose mould has no OBJ on disk: fetched when first opened
        (_fetch_mould), then fitted like _auto's. Such prints are in the Library since the folders
        of one's own are no longer read (config.RETIRED): their mould was found there, so a fetch
        left it out. LDD's designs are not the Builder app's to fetch."""
        from ..ldd import design_of
        return (bool(design) and re.fullmatch(r"\d{8}", design) is not None and design_of(design) is None
                and design not in TILES and design not in CURVED_PARTS and not cls._auto(design, objs))

    @staticmethod
    def _fetch_mould(design) -> str | None:
        """Fetch the design's mould from the Builder app, by the first of its numbers the app has
        (autoparts.obj_stems): that number, None when the app has none of them."""
        from .. import autoparts
        for stem in autoparts.obj_stems(design):
            try:
                builder_app.import_brick(stem)
                return stem
            except LookupError:
                continue
        return None

    def api_autopart(self, body):
        """Fit (or load the cached fit of) a design from the texture folder and return its part.
        A mould that is not on disk is fetched from the Builder app first (_fetchable).
        {"job": true}: in the background, {"job": id} to follow with /api/builder/job."""
        from .. import autoparts
        if body.get("job"):
            return self._progress_job(lambda: self.api_autopart({**body, "job": False}))
        image = os.path.basename(body.get("image") or "")
        design = lego_parts.without_rev(body["design"])
        if self._fetchable(design):
            progress.done(0, "Fetching its mould from the LEGO Builder app")
            if not self._fetch_mould(design):
                raise FileNotFoundError(f"The mould of design {design} is not on this computer, and the LEGO Builder app "
                                        f"has none of {', '.join(autoparts.obj_stems(design))}")
        design = self._settle(image, design)
        if design not in CURVED_PARTS and not autoparts.ensure(design, self._faces.get(design, {})):
            raise FileNotFoundError(f"no original geom OBJ for design {design}")
        made = self._ensure_base(design)
        return {"part": self._part_entry(design), "partners": self._partners(image, design),
                "design": design, "base_made": made}

    def _settle(self, image: str, design: str) -> str:
        """The design a print is fitted as: `design`, or that of another revision of its mould's mesh
        (revisions.py). The mould's other prints are settled along, so a shared base is made of
        those that belong on it. One that can't be settled (offline) is fitted as before."""
        if not revisions.may_differ(design):
            return design
        progress.done(0, "Looking up the mesh revision of the print")
        changed, failed = False, None
        for f, _low, m, now in sorted((r for r in self._rows if r[2] and r[2].group(3) == design),
                                      key=lambda r: r[0] != image):  # the one asked for first
            got, settled = revisions.design_for(f, wait=True)
            if not settled and not failed:
                try:
                    got = revisions.settle(f)
                except Exception as e:  # noqa: BLE001 - offline, or gone from the Builder app
                    failed = e
                    print(f"mesh revision of {f}: {type(e).__name__}: {e}")
            changed |= got != now
        if changed:
            self.reload()
        return revisions.design_for(image, wait=True)[0] if revisions.design_in(image) == design else design

    def api_revisions(self, q):
        """The mesh revisions a print can be put on, for Change fit ({image}: revisions.listing)."""
        return revisions.listing(q.get("image", [""])[0])

    def _fit_later(self, files) -> None:
        """Fit the designs of newly imported textures in the background, so they open at once."""
        # by design, or the file where its mesh revision is not looked up yet
        designs = sorted({g if settled else f for f in files if NAME_RE.match(f)
                          for g, settled in [revisions.design_for(f)]})
        with self._lock:
            self._fit_queue += [d for d in designs if d not in self._fit_queue]
            if self._fit_worker and self._fit_worker.is_alive():
                return
            self._fit_worker = threading.Thread(target=self._fit_queued, daemon=True)
        self._fit_worker.start()

    def _fit_queued(self) -> None:
        from .. import autoparts
        while True:
            while self._fits_open:  # the user's own fit goes first
                time.sleep(0.2)
            with self._lock:
                if not self._fit_queue:
                    return
                design = self._fit_queue.pop(0)
            if design.endswith(".png"):
                design = self._settle(design, revisions.design_in(design))
            if design in lego_parts.BY_DESIGN or not self._auto(design):
                continue
            try:
                autoparts.ensure(design, self._faces.get(design, {}))
            except Exception as e:  # noqa: BLE001 - it is fitted (and fails visibly) when opened instead
                errlog.error(e, "fit", design)

    @contextlib.contextmanager
    def _fit_open(self):
        """A fit the user waits on: background fits hold back till it is done."""
        with self._lock:
            self._fits_open += 1
        try:
            yield
        finally:
            with self._lock:
                self._fits_open -= 1

    def _progress_job(self, work):
        """Run work() as a job its progress (progress.py) reports to, in tenths of a percent."""
        def run(job):
            job.update(total=1000, unit="%", stopping="Stopping…")

            def report(at, label):
                job.update(done=round(1000 * at), label=label or job["label"])
            with self._fit_open(), progress.reporting(report, lambda: job["cancel"]):
                return work()
        return self._start_job(run)

    def _ensure_base(self, design: str) -> bool:
        """A mould LDraw lacks always gets a shared base: the first print of it opened (in any
        project) makes one with the default settings from every print of it the texture folders
        hold, and later prints are saved against it. Edit base changes it."""
        from .. import bases
        try:
            fam = self._family(design)
            if fam and (bases.missing(fam["stem"]) or self._base_mixed(fam["stem"])):
                progress.restart("Making the shared base of its mould")
                with progress.no_cancel():
                    self.api_base_freeze({"design": design, "auto": True})
                return True
        except Exception as e:  # noqa: BLE001 - the print still opens, saved whole
            print(f"shared base for {design}: {e}")
        return False

    def _base_mixed(self, stem: str) -> bool:
        """Whether a base made on its own counts prints that belong on another revision of the mesh
        (made before those were told apart): their patches are in the wrong places."""
        from .. import bases
        b = bases.load(stem) or {}
        rev = lambda name: name[len(lego_parts.without_rev(name)):]
        return bool(b.get("auto")) and any(
            rev(revisions.design_for(p["texture"])[0] or "") != rev(stem) for p in b.get("prints", []))

    def api_autopart_override(self, body):
        """Pin a design's fit ({design, ldraw, stem}) and return it like api_autopart.
        With "revision" ("" for automatic), first the mesh revision of the print {image}, which can
        make it another design; the rest is then only pinned when it is given.

        ldraw: the LDraw part to cut the print into, "original" for the OBJ itself.
        stem: the OBJ the original geometry comes from, named as api_original_search names it.
        Either empty puts that side back to automatic; both sides are set at once.
        """
        from .. import autoparts
        if body.get("job"):
            return self._progress_job(lambda: self.api_autopart_override({**body, "job": False}))
        design = body["design"]
        if "revision" in body:
            progress.done(0, "Fetching the mesh revision")
            design = revisions.choose(os.path.basename(body["image"]), body["revision"])
            self.reload()
            if "ldraw" not in body:
                return self.api_autopart({**body, "design": design})
        if design not in self._faces:
            raise FileNotFoundError(f"no textures for design {design}")
        autoparts.ensure(design, self._faces[design])  # its faces, in case it was never opened
        if not autoparts.set_override(design, body.get("ldraw"), body.get("stem"), body.get("turn")):
            raise FileNotFoundError(f"no original geom OBJ for design {design}")
        with self._lock:
            self._cache.clear()
        return self.api_autopart({**body, "design": design})

    def api_ldraw_search(self, q):
        """LDraw parts for the override box: by number, then by words of the title."""
        from ..ldraw_lib import search_parts
        return [{"part": n, "title": t} for n, t in search_parts(q.get("q", [""])[0])]

    @staticmethod
    def api_original_search(q):
        """Original-geometry OBJs for the override box: every one the three folders hold,
        whichever design it belongs to, each labelled with the folder it came from.

        q: a substring of the stem or of the mould's LDD name; limit caps the list.
        """
        from ..autoparts import ldraw_title
        from ..geomdump import SOURCES, obj_sources
        from ..ldd import design_title
        want, limit = q.get("q", [""])[0].strip().lower(), int(q.get("limit", ["60"])[0])
        out = []
        for stem, (source, _) in obj_sources().items():
            name = design_title(stem)  # LDD's own name for the mould, "" for the other sources
            if want and want not in stem.lower() and want not in name.lower():
                continue
            out.append({"stem": stem, "source": source, "sourceName": SOURCES[source], "title": name})
        out.sort(key=lambda r: (not r["stem"].lower().startswith(want), r["stem"]))
        out = out[:limit]
        for r in out:  # only the listed few: an LDraw title costs a look through the library
            r["title"] = r["title"] or PART_TITLES.get(r["stem"]) or ldraw_title(r["stem"])
        return out

    # -- Parts mode: a part LDraw lacks, plain, from its original geometry (plain_part.py) --------
    def api_plain_parts(self, q):
        """The parts LDraw lacks that the Parts mode can work on: those built from their original
        geometry so far, the Library's designs with an OBJ not fitted yet (unless the part index
        knows an LDraw part for them), and, searching, any OBJ whose number or LDD name has q in
        it: [{stem, title, design, fitted, library}]. fitted: listed first; library: in the Library."""
        from .. import autoparts, lego_parts as lp, plain_part
        want = (q or {}).get("q", [""])[0].strip().lower()
        match = lambda *xs: not want or any(want in (x or "").lower() for x in xs)
        fitted = [{**p, "fitted": True, "library": True} for p in plain_part.parts()]
        seen = {p["stem"] for p in fitted}
        # the Library's designs fitted when opened: the Parts mode needs only their OBJ
        objs, lk = autoparts.ObjLookup(), self._tex_lookups()
        first: dict = {}
        for f, _, _, design in self._rows:
            if design and design not in first:
                first[design] = f
        pending = []
        for design, f in first.items():
            if not self._auto(design, objs):
                continue
            stem = objs.stem(design)
            if not stem or stem in seen or self._tex_part(f, lk)[2]:
                continue  # an LDraw part is known for it: nothing to make
            seen.add(stem)
            name = autoparts.design_name(design)
            pending.append({"stem": stem, "design": design, "fitted": False, "library": True,
                            "title": name or f"Design {lp.design_number(design)}"})
        out = [p for p in fitted + sorted(pending, key=lambda p: p["title"].lower())
               if match(p["stem"], p["title"], p.get("design"))]
        if not want:
            return out
        more = [{"stem": r["stem"], "title": r["title"] or r["stem"], "design": None, "fitted": False,
                 "source": r["sourceName"]} for r in App.api_original_search({"q": [want], "limit": ["40"]})
                if r["stem"] not in seen]
        return out + more

    @staticmethod
    def _plain_mesh(stem: str) -> bool:
        """The mould's mesh is on disk, fetched from the Builder app now when it was not: True when
        it was fetched. The list names moulds whose mesh is no longer read: a fit cached while it
        came from a folder of one's own (config.RETIRED), which a fetch then left out as there
        already. LDD's moulds (ldd-3626) and one's own OBJs are not the Builder app's to fetch."""
        from ..geomdump import obj_path
        if obj_path(stem) or not re.fullmatch(r"\d+", stem):
            return False
        try:
            builder_app.import_brick(stem)
        except Exception as e:  # noqa: BLE001 - not in the Builder app, or it can't be reached
            raise FileNotFoundError(f"The mesh of mould {stem} is not on this computer, and fetching it from the "
                                    f"LEGO Builder app failed ({type(e).__name__}: {e})") from e
        return True

    def _plain(self, body):
        from .. import plain_part
        stem = str(body.get("stem") or "")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", stem):
            raise ValueError("No part chosen")
        self._plain_mesh(stem)
        s = plain_part.Settings.of(body.get("settings"))
        header = self._header({"header": body.get("header") or {"category": ""}, "author": body.get("author"),
                               "title": str(body.get("title") or "").strip()})
        return plain_part.build(stem, s, name=os.path.basename(str(body.get("name") or "")) or None,
                                header=header, title=str(body.get("title") or ""),
                                edits=[e for e in body.get("edits") or [] if isinstance(e, dict)])

    def api_plain_build(self, body):
        """The part with the settings, not saved: {name, text, files, stats, view} (view: the 3D view's data)."""
        b = self._plain(body)
        also = [{"name": n, "text": t} for n, t in b.subfiles]
        out = {"name": b.name, "text": b.text, "files": [{"name": n, "text": t} for n, t in b.subfiles],
               "stats": b.stats, "view": self._flat_with(b.text, also, b.stats["faces"])}
        if body.get("orig"):  # LEGO's mesh as it is (no merging, reducing or quads), to set beside it
            from .. import plain_part
            o = plain_part.build(body["stem"], plain_part.Settings(weld=0.0, error=0.0, quads=False, subparts=False,
                                                                   angles=plain_part.Settings.of(body.get("settings")).angles),
                                 name="original.dat", title="Original mesh")
            out["orig"] = {**self._flat_view(o.text, o.stats["faces"]), "stats": o.stats}
        return out

    def api_plain_save(self, body):
        """Write the part and its subparts to the output folder (subparts in its s folder)."""
        b = self._plain(body)
        out_dir = body.get("out_dir") or self.out_dir
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, b.name)
        self._write_dat(path, b.text)
        if b.subfiles:
            symmetry.write_files(out_dir, b.subfiles)
        return {"path": os.path.abspath(path), "subparts": [n for n, _ in b.subfiles], "stats": b.stats}

    def _partners(self, f: str, design: str) -> dict:
        m = NAME_RE.match(f)
        if not m or design not in CURVED_PARTS:
            return {}
        g = m.group(3)
        return {face: self._by_key[(m.group(1), m.group(2), g, face)]
                for face in CURVED_PARTS[design][1] if (m.group(1), m.group(2), g, face) in self._by_key}

    def api_custom_inspect(self, body):
        """The objects in an OBJ the user picked, to choose which carry the print."""
        from .. import autoparts
        names = autoparts.obj_objects(body["obj"])
        decos = [n for n in names if n.startswith("VME_")]
        return {"objects": names, "suggested": decos or [next((n for n in autoparts.PLAIN_OBJECTS if n in names), names[0])]}

    def api_custom_add(self, body):
        """Save and fit a custom part: an OBJ with UVs, the objects that carry prints, an optional LDraw part."""
        from .. import autoparts
        faces = [(str(f).strip() or obj, obj) for f, obj in body["faces"]]
        if not faces:
            raise ValueError("pick at least one object that carries the print")
        spec = autoparts.add_custom(body["name"], body["obj"], faces, (body.get("ldraw") or "").strip() or None,
                                    body.get("title", ""))
        return {"part": self._part_entry(spec.design)}

    def api_custom_refit(self, body):
        """Change a custom part ({design, ldraw: an LDraw part or none for the mesh itself, obj:
        another mesh, optional}) and return it like api_autopart. {"job": true}: in the background."""
        from .. import autoparts
        if body.get("job"):
            return self._progress_job(lambda: self.api_custom_refit({**body, "job": False}))
        design = str(body.get("design") or "")
        if not design.startswith("custom-"):
            raise ValueError("not a custom part")
        ldraw = body.get("ldraw")
        spec = autoparts.set_custom(design[len("custom-"):], None if ldraw in (None, "", "original") else str(ldraw),
                                    body.get("obj") or None)
        with self._lock:
            self._cache.clear()
        return {"part": self._part_entry(spec.design)}

    def _matches(self, q, objs):
        """(file, name match, design) for the texture list's search and filter.
        objs: this request's autoparts.ObjLookup."""
        terms = (q.get("q", [""])[0]).lower().split()  # every word, in any order
        recent = q.get("recent", ["0"])[0] == "1"
        tiles_only = q.get("tiles", ["0"])[0] == "1" and not recent  # what was just imported shows, supported or not
        ldraw = q.get("ldraw", ["all"])[0]  # "only" the textures whose part LDraw has, "hide" them, or "all"
        lk = self._tex_lookups() if ldraw in ("only", "hide") else None
        known: dict = {}  # per design, not per file: thousands of torsos are one look-up
        meta = self._search_text(objs) if terms else {}
        for f, low, m, design in self._rows:
            if recent and f not in self._recent:
                continue
            if terms:
                more = meta.get(f, "")
                if not all(builder_app.term_hit(t, low, more) for t in terms):
                    continue
            if tiles_only:
                if design not in known:
                    known[design] = (design in TILES or design in CURVED_PARTS or _sticker(design) or self._auto(design, objs)
                                     or self._fetchable(design, objs))
                if not known[design]:
                    continue
            if lk and (ldraw == "only") != bool(self._tex_part(f, lk)[2]):
                continue
            yield f, m, design

    @staticmethod
    def _tex_lookups() -> tuple[dict, dict, dict]:
        """What _tex_part looks in, got once for a whole list."""
        return builder_app.texture_elements(wait=False), builder_app.catalog().elements, builder_app.ldraw_parts()

    def _tex_part(self, f: str, lk: tuple | None = None) -> tuple[str, str, str | None]:
        """(element, Rebrickable part, LDraw part: "" none, None not looked up yet) of a texture the
        part index knows, from its file name; ("", "", None) for the rest."""
        tex_els, els, known = lk or self._tex_lookups()
        el = tex_els.get(f[:-4].lower(), "")
        part = els.get(el, {}).get("part", "") if el else ""
        return el, part, known.get(part) if part else None

    def _search_text(self, objs=None) -> dict[str, str]:
        """What is known of each texture beyond its name, lower-case: its part, face, the elements
        and sets the part index has its print in, the open project's names for it, and for LDD's
        prints Rebrickable's name. Worked out again when the files, the project or the
        background look-ups change; until those finish, what is known so far."""
        words = builder_app.decoration_words(wait=False)
        proj = self.project
        key = (self._rows_gen, bool(words), self._lde_ready, id(proj), len(proj.items) if proj else 0)
        if key == self._meta_key:
            return self._meta
        named: dict = {}  # decoration -> what the project calls its pieces, and their sets
        if proj:
            sets = {s.get("sku"): s.get("name", "") for s in proj.data.get("sources", [])}
            for it in proj.items:
                if it.get("decoration"):
                    named.setdefault(it["decoration"], []).extend(
                        x for x in (it.get("name"), it.get("element"), it.get("part"), it.get("source"),
                                    sets.get(it.get("source"))) if x)
        labels: dict = {}
        meta = {}
        for f, low, m, design in self._rows:
            if design not in labels:
                labels[design] = self._part_label(design, objs).lower()
            bits = [labels[design]]
            if m:
                deco = m.group(1)
                bits += [m.group(4).lower(), words.get(deco, ""), " ".join(named.get(deco, ())).lower()]
                if self._lde_ready and deco not in words:
                    bits += [f"{e['name']} {e['part']}".lower() for e in builder_app.lego_design_elements(deco)]
            elif f in self._stickers:
                bits.append("sticker")
            meta[f] = " ".join(b for b in bits if b)
        self._meta, self._meta_key = meta, key
        return meta

    def _sticker_info(self, design) -> stickers.StickerInfo | None:
        return next((i for i in self._stickers.values() if i.design == design), None)

    def _part_label(self, design, objs=None):
        if _sticker(design):
            info = self._sticker_info(design)
            sets = ", ".join((info.sheet.get("sets") if info else None) or [])
            return f"Sticker sheet {design[8:]}" + (f" (set {sets})" if sets else "")
        if design in TILES:
            p, x, z, _ = TILES[design]
            return f"{p} Tile {z} x {x}"
        if design in CURVED_PARTS:
            from .. import autoparts
            p = flatparts.real(CURVED_PARTS[design][0])
            auto = " · autoconverted" if not design.startswith("custom-") and autoparts.is_original(p) else ""
            return f"{App._rev_label(p)} {PART_TITLES.get(p, p)}{auto}"
        if self._auto(design, objs):
            from .. import autoparts, lego_parts as lp
            name = autoparts.design_name(design)
            number = self._rev_label(lp.design_number(design) + design[len(lp.without_rev(design)):])
            return f"{number}{' ' + name if name else ''} (fitted when opened)"
        if self._fetchable(design, objs):
            from .. import autoparts, lego_parts as lp
            name = autoparts.design_name(design)
            return f"{lp.design_number(design)}{' ' + name if name else ''} (mould fetched when opened)"
        if not design:
            return "Other images"
        from .. import autoparts
        stems = objs.stems(design) if objs else autoparts.obj_stems(design)
        return f"Design {design[2:].lstrip('0')} (no {' / '.join(s + '.obj' for s in stems)} in the GeomDump or Builder app folder)"

    def api_groups(self, q):
        """Texture counts per part, supported parts first and biggest first, for the collapsible list."""
        from .. import autoparts
        objs = autoparts.ObjLookup()
        counts: dict = {}
        for _, _, design in self._matches(q, objs):
            counts[design] = counts.get(design, 0) + 1
        groups = [{"design": d or "", "label": self._part_label(d, objs), "count": n,
                   "known": d in TILES or d in CURVED_PARTS or self._auto(d, objs) or _sticker(d) or self._fetchable(d, objs)}
                  for d, n in counts.items()]
        groups.sort(key=lambda g: (not g["known"], -g["count"]))
        return {"total": sum(counts.values()), "groups": groups}

    def api_textures(self, q):
        off, lim = int(q.get("offset", ["0"])[0]), int(q.get("limit", ["200"])[0])
        only = q.get("design", [None])[0]
        from .. import autoparts
        objs = autoparts.ObjLookup()
        hits = [(f, m, design) for f, m, design in self._matches(q, objs) if only is None or (design or "") == only]
        return {"total": len(hits), "items": [self._tex_item(*h, objs) for h in hits[off:off + lim]]}  # only the page shown

    def _tex_item(self, f, m=None, design=None, objs=None):
        """A texture as the list shows it: its part, and the other printed faces for torsos and heads."""
        if f in self._stickers:
            return self._sticker_item(f)
        if m is None:
            m = NAME_RE.match(f)
        settled = True
        if m:
            design, settled = revisions.design_for(f)
        auto = self._auto(design, objs) or self._fetchable(design, objs)  # either way the page asks api_autopart
        known = design in TILES or design in CURVED_PARTS or auto
        item = {"name": f, "design": design, "tile": design in TILES, "known": known, "auto": auto,
                "print": self._print_description(m.group(1)) if m else ""}
        if not settled:  # the page asks api_autopart, which finds the mesh revision it is for
            item["unsettled"] = True
        el, part, ldraw = self._tex_part(f)
        if el:  # its element (for the part's picture), and the LDraw part when known (the page asks for the rest)
            item.update(element=el, rb=part)
            if ldraw is not None:
                item["ldraw"] = ldraw
        if m and (design in CURVED_PARTS or auto):
            item["face"] = m.group(4).capitalize()
            # every printed face of the same decoration, to build the whole part
            item["partners"] = self._partners(f, design)
        return item

    def _print_description(self, deco: str) -> str:
        """What the decoration shows, for the part's LDraw title: from the name the open project keeps
        for it (fetched from a set), else from the part index once its names are ready (never waited for)."""
        it = next((it for it in self.project.items if it.get("decoration") == deco and it.get("name")), None) \
            if self.project else None
        if it:
            found = builder_app.print_description(it["name"], builder_app.part_name(builder_app.rb_base(it.get("part") or "")))
            if found:
                return found
        return builder_app.decoration_description(deco, wait=False)

    def _sticker_item(self, f) -> dict:
        """A sticker as the list shows it, with its sheet as the part to open it on."""
        info = self._stickers[f]
        x, z = info.size()
        return {"name": f, "design": info.design, "tile": False, "known": True, "auto": False,
                "sticker": {"element": info.element, "index": info.index, "name": info.name, "title": info.title(),
                            "shape": info.sticker.get("shape"), "x": round(x / 20, 3), "z": round(z / 20, 3),
                            "placements": len(info.placements())},
                "part": {"design": info.design, "kind": "sticker", "part": None, "faces": [],
                         "title": "Sticker", "label": self._part_label(info.design)}}

    # -- what the page remembers between runs (see `store` in index.html) -----------------------
    @staticmethod
    def _prefs_path() -> str:
        return os.path.join(os.path.dirname(config.config_path()), "ui.json")

    def prefs(self) -> dict:
        try:
            with open(self._prefs_path(), encoding="utf-8") as f:
                d = json.load(f)
            return {str(k): str(v) for k, v in d.items()} if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def api_prefs(self, body):
        """Merge {key: value} into what the page remembers (a null value forgets the key)."""
        with self._lock:
            d = self.prefs()
            for k, v in (body or {}).items():
                if v is None:
                    d.pop(str(k), None)
                else:
                    d[str(k)] = str(v)[:20000]
            os.makedirs(os.path.dirname(self._prefs_path()), exist_ok=True)
            tmp = self._prefs_path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=1, sort_keys=True)
            os.replace(tmp, self._prefs_path())
        return {"ok": True}

    def api_settings(self, _q=None):
        return {"settings": config.load(), "check": config.check(), "path": config.config_path(),
                "developer": config.developer()}

    def api_save_settings(self, body):
        config.save(body.get("settings", {}))
        self.reload()
        one = project.singles()
        if one and self.project and self.project.kind == "singles":
            self.project = one
        return self.api_settings()

    @staticmethod
    def api_update(q=None):
        """Is a newer tex2ldraw out? (updates.check: GitHub's latest release, kept an hour unless ?force=1)."""
        from .. import updates
        force = bool(q and (q.get("force") or [""])[0] not in ("", "0"))
        can, why = updates.can_update()
        return {**updates.check(force=force), "auto": config.get("auto_update") == "on", "can_update": can, "why": why}

    quit = None  # set by the app's window (window.py): close it, which ends the program

    def api_update_install(self, _body):
        """Update now: put the latest release in this app's place (updates.install) and start it
        again. In the background: {"job": id} to follow with /api/builder/job, whose result is
        {"version"} or, when the update could not be done, {"failed": the sentence saying why}. A
        moment after the job has ended well, the new version starts and this one closes."""
        from .. import updates

        def work(job):
            job.update(stopping="Stopping…")
            info = updates.check()
            if info.get("error") or not info.get("newer"):
                raise ValueError(info.get("error") or "This is the latest version already.")

            def report(done, total, label):
                job.update(done=done, total=total, label=label, unit="%")
            try:
                path = updates.install(info, report, lambda: job["cancel"])
            except (updates.Refused, ValueError) as e:  # said as it is: nothing went wrong in the app
                return {"failed": str(e)}
            except OSError as e:  # offline, a file in use, …
                errlog.error(e, "job", "update")
                return {"failed": f"The new version could not be downloaded or put in place ({type(e).__name__}: {e})."}
            job.update(total=0, label=f"Starting Tex2LDraw {info['latest']}…")

            def restart():
                try:
                    updates.relaunch(path)
                finally:
                    last = threading.Timer(5.0, os._exit, [0])  # should the window not close
                    last.daemon = True
                    last.start()
                    (self.quit or (lambda: os._exit(0)))()
            threading.Timer(1.5, restart).start()  # the page hears that it went well first
            return {"version": info["latest"]}
        return self._start_job(work)

    @staticmethod
    def api_update_auto(body):
        """Turn the check at start on or off (only that setting: no folders read again)."""
        config.save({"auto_update": "on" if body.get("on") else "off"})
        return {"auto": config.get("auto_update") == "on"}

    @staticmethod
    def api_update_open(body):
        """Open the new version's download or release page in the system's browser (GitHub only)."""
        import webbrowser
        from .. import updates
        url = str(body.get("url") or "")
        if not updates.OURS.match(url):
            raise ValueError("Only Tex2LDraw's release pages open from here")
        webbrowser.open(url)
        return {"ok": True}

    UNOFFICIAL_URL = "https://library.ldraw.org/library/unofficial/ldrawunf.zip"

    def api_unofficial_update(self, _body):
        """Download the Parts Tracker's unofficial parts (ldrawunf.zip, updated there every day)
        next to the settings (library.downloaded()), replacing the last download: parts submitted
        since then count as in LDraw. The settings and the user's own folders are left as they
        are; the download is searched after them. In the background: {"job": id} to follow with
        /api/builder/job."""
        import urllib.request
        from .. import library, ldraw_lib

        def work(job):
            dest = library.downloaded()
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            tmp = dest + ".download"
            job.update(label="Downloading ldrawunf.zip from library.ldraw.org", unit="%")
            try:
                req = urllib.request.Request(self.UNOFFICIAL_URL, headers={"User-Agent": "tex2ldraw"})
                with urllib.request.urlopen(req, timeout=60, context=net.SSL) as r, open(tmp, "wb") as f:
                    job["total"] = int(r.headers.get("Content-Length") or 0)
                    while chunk := r.read(1 << 20):
                        if job["cancel"]:
                            raise progress.Cancelled
                        f.write(chunk)
                        job["done"] += len(chunk)
                ok = library.zip_base(tmp) is not None
                library.close_zip(tmp)
                if not ok:
                    raise ValueError("the download is not a zip of LDraw parts")
                library.close_zip(dest)
                os.replace(tmp, dest)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
            job.update(label="Reading the new parts…", total=0)
            library.reset()
            ldraw_lib.forget()
            builder_app.forget_ldraw_misses()
            self.reload()
            # what the Builder app lists as not in LDraw is looked up again (the library's stamp changed)
            threading.Thread(target=builder_app.update_ldraw_parts, daemon=True).start()
            return {"path": dest}
        return self._start_job(work)

    # -- Review: a patterned part on the Parts Tracker against LEGO's own part (review.py) -----
    @staticmethod
    def api_review_parts(q):
        """The tracker's patterned parts: ?q= words that must all be in the name, title, author or
        keywords; ?show= all | original (LEGO's own part is found) | none. At most 400 at a time."""
        from .. import review
        words = [w.removesuffix(".dat") for w in q.get("q", [""])[0].lower().split()]  # a file name finds its part (#79)
        show = q.get("show", ["all"])[0]
        rows = review.list_rows()
        hit = [r for r in rows if all(w in r["words"] for w in words)
               and (show == "all" or (show == "original") == bool(r["original"]))]
        return {"total": len(rows), "matching": len(hit), "with_original": sum(bool(r["original"]) for r in rows),
                "items": [{k: v for k, v in r.items() if k != "words"} for r in hit[:400]],
                "downloaded": review.downloaded(), "connected": rebrickable.connected()}

    def api_review_open(self, body):
        """Open a tracker part for review ({name, fresh, again}): its file as the tracker has it now
        (fresh, the default; else the downloaded one; again: read now, not the copy of the last minutes), LEGO's own part fetched and fitted to it,
        the colours of each side and what Rebrickable's free lists know. {"job": true}: in the
        background, {"job": id} to follow with /api/builder/job."""
        from .. import review
        if body.get("job"):
            return self._progress_job(lambda: self.api_review_open({**body, "job": False}))
        o = review.open_part(str(body.get("name") or ""), fresh=body.get("fresh", True), again=bool(body.get("again")))
        tp, orig = o.part, o.original
        view = self._flat_view(o.text, sum(line.split()[:1] in (["3"], ["4"]) for line in o.text.splitlines()),
                               extra_dirs=o.dirs)
        return {**self._review_original(o), "name": tp.name, "title": tp.title, "kind": tp.kind, "author": tp.author, "assembly": tp.assembly,
                "keywords": list(tp.keywords), "history": list(tp.history[-6:]), "fresh": o.fresh,
                "downloaded": review.downloaded(), "view": view,
                "facts": (free := review.facts(tp, orig, self.colors)), "header": review.header_check(tp, free),
                "named": review.named_colours(free["name"], self.colors),
                "rb_names": review.colour_names(self.colors)[0]}

    def _review_original(self, o) -> dict:
        """LEGO's part of an open part and the colours of each side: what changes when its print
        is moved to another surface (api_review_surface)."""
        from .. import review
        tp, orig = o.part, o.original
        code = self._lego_colour(o.mould.material) if o.mould else None
        textures = sorted({t for t, _ in o.prints.values()})
        return {"original": {"found": orig.found and o.objs is not None, "how": orig.how, "error": o.error,
                             "reason": o.error or orig.reason, "part": orig.part, "element": orig.element,
                             "decoration": orig.decoration, "mould": o.mould.design if o.mould else "",
                             "residual": round(o.residual, 2), "turned": round(o.turned), "turned_by_hand": o.turned_by_hand, "hand": tp.name.lower() in review.overrides(),
                             "color": code, "colors": sorted(set(o.regions.values())), "textures": textures,
                             "placing": o.placing if o.objs else {},
                             "objects": review.original_objects(o) if o.objs else []},
                "colours": {"tracker": review.part_colours(o.flat),
                            "original": review.texture_colours([p for p in map(review.texture_path, textures) if p],
                                                               self.colors) if textures else []}}

    def api_review_surface(self, body):
        """Lay a print of LEGO's on another surface of the mould ({name, texture, choice: a
        surface id, or none for the one found by itself}); kept for the part."""
        from .. import review
        o = review.opened(str(body.get("name") or ""))
        review.set_surface(o, str(body.get("texture") or ""), str(body.get("choice") or ""))
        return self._review_original(o)

    def api_review_turn(self, body):
        """Turn LEGO's part about its upright axis ({name, by: degrees more, or none for the turn
        found by itself}); kept for the part."""
        from .. import review
        o = review.opened(str(body.get("name") or ""))
        review.set_turn(o, None if body.get("by") is None else float(body["by"]))
        return self._review_original(o)

    @staticmethod
    def _lego_colour(material: str) -> int | None:
        """The LDraw colour of a LEGO colour (material) id, None when LDConfig names none for it."""
        from ..colors import lego_colors
        try:
            return lego_colors().get(str(material))
        except (OSError, ValueError):
            return None

    @staticmethod
    def api_review_check(body):
        """Overlaps and gaps among the open part's faces ({name, tolerance LDU})."""
        from .. import review
        o = review.opened(str(body.get("name") or ""))
        return review.face_check(o.flat, float(body.get("tolerance") or review.TOLERANCE),
                                 o.text, o.dirs, o.part.name + ".dat")

    @staticmethod
    def api_review_rectify(body):
        """The open part's triangles that make quads, file by file ({name}; review.rectify_check)."""
        from .. import review
        o = review.opened(str(body.get("name") or ""))
        return review.rectify_check(o.part.name + ".dat", o.text, o.dirs)

    def api_review_diff(self, body):
        """Where the open part's colours differ from LEGO's print ({name, tolerance LDU})."""
        from .. import review
        o = review.opened(str(body.get("name") or ""))
        if not o.objs or not o.prints:
            raise ValueError("No print of LEGO's to compare with")
        code = self._lego_colour(o.mould.material) if o.mould else None
        return review.diff_check(o, self.colors, float(body.get("tolerance") or review.DIFF_TOLERANCE), code)

    def api_review_facts(self, q):
        """What Rebrickable's API adds for the open part (?name=), with a key: {} without one.
        "header": the header held against it (review.header_check)."""
        from .. import review
        o = review.opened(q.get("name", [""])[0])
        try:
            got = review.facts_api(o.original.part or review.rebrickable_part(o.part)[0])
            return {**got, "header": review.header_check(o.part, review.facts(o.part, o.original, self.colors), got)} if got else {}
        except rebrickable.KeyRefused:
            return {"error": "Rebrickable refused the key"}
        except OSError as e:
            return {"error": f"Rebrickable can't be reached: {e}"}

    @staticmethod
    def api_review_original(body):
        """Name a tracker part's original by hand ({name, element} or {name, design, decoration});
        neither: back to the one found by itself. The part is then opened again."""
        from .. import review
        name = str(body.get("name") or "")
        if name.lower() not in review.tracker_parts():
            raise ValueError(f"{name} is not a patterned part of the unofficial parts")
        return {"picked": review.set_original(name, body.get("element"), body.get("design"), body.get("decoration"))}

    @staticmethod
    def api_review_page(body):
        """Open the part's page on the Parts Tracker, Rebrickable or BrickLink, or the Rebrickable
        page of a set it is in ({site: "set", set}) or LEGO's page of an element ({site: "element",
        element}), in the system's browser."""
        import webbrowser
        from .. import review
        tp = review.tracker_parts().get(str(body.get("name") or "").lower())
        if tp is None:
            raise ValueError("No such part")
        url = review.page_url(tp, str(body.get("site") or "tracker"), str(body.get("part") or ""),
                              str(body.get("set") or body.get("element") or ""))
        if not body.get("look"):
            webbrowser.open(url)
        return {"url": url}

    # -- Rebrickable: the key is pasted here, checked once and kept in the OS keychain;
    # the user logs in on rebrickable.com itself, the app never sees the password
    def api_rebrickable(self, _q=None):
        return rebrickable.status()

    def api_rebrickable_key(self, body):
        key = str(body.get("key") or "").strip()
        if not re.fullmatch(r"[0-9A-Za-z]{16,64}", key):
            raise ValueError("That doesn't look like a Rebrickable API key (letters and digits, from Settings > API)")
        try:
            rebrickable.validate(key)
        except rebrickable.KeyRefused:
            raise ValueError("Rebrickable refused this key") from None
        except OSError as e:
            raise ValueError(f"Rebrickable can't be reached: {e}") from None
        rebrickable.set_key(key)
        self.reload()
        return rebrickable.status()

    def api_rebrickable_disconnect(self, _body):
        rebrickable.clear_key()
        self.reload()
        return rebrickable.status()

    @staticmethod
    def api_rebrickable_open(body):
        import webbrowser
        # with a part (or a texture's design): that part's page instead of the key page
        if body.get("part") or body.get("design"):
            part = body.get("part") or _rb_print(body.get("design", ""), body.get("decoration", ""))
            url = rebrickable.part_page(part, _mould_of(body.get("design", "")))
            if not url:
                raise ValueError("No Rebrickable part to open")
            if body.get("look"):  # only which page it would be: the print's, or (part "") the mould's search
                return {"part": part, "mould": _mould_of(body.get("design", ""))}
        else:
            # the user's own browser, where they may already be logged in; the name is only used for this link
            url = rebrickable.key_page(body.get("user", ""))
        webbrowser.open(url)
        return {"ok": True}

    def api_pick_folder(self, body):
        """A native folder dialog on this computer (the server runs locally); {zip: true}
        picks a .zip file instead (the LDraw library's complete.zip, ldrawunf.zip)."""
        zip_file = bool(body.get("zip"))
        start = body.get("start") or None
        if zip_file and start and os.path.isfile(start):
            start = os.path.dirname(start)
        if self.pick_folder:
            path = self.pick_folder(start, body.get("title"), zip_file)
            return {"path": os.path.normpath(path) if path else None}
        import queue
        out: queue.Queue = queue.Queue()

        def ask():
            try:
                import tkinter
                from tkinter import filedialog
                root = tkinter.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                if zip_file:
                    path = filedialog.askopenfilename(initialdir=start, title=body.get("title") or "Choose a zip",
                                                      filetypes=[("Zip files", "*.zip"), ("All files", "*.*")])
                else:
                    path = filedialog.askdirectory(initialdir=start, title=body.get("title") or "Choose folder")
                root.destroy()
                out.put({"path": os.path.normpath(path) if path else None})
            except Exception as e:  # no Tk on this Python: the page falls back to typing the path
                out.put({"path": None, "error": f"{type(e).__name__}: {e}"})
        threading.Thread(target=ask, daemon=True).start()
        return out.get()

    # -- project -------------------------------------------------------------
    def _project(self, folder: str = "") -> project.Project:
        """The open project, or the one in folder: the page shows a project without opening it, so the
        part being worked on stays in its own."""
        if folder and not (self.project and project._same(folder, self.project.folder)):
            return project.Project.open(folder)
        if not self.project:
            raise ValueError("no project open")
        return self.project

    @staticmethod
    def _item_design(it: dict) -> str:
        """The design a project part is fitted as: the one in its textures' names, or that of the
        mesh revision they are for. The project file keeps the former."""
        tex = next((t for t in it.get("textures") or [] if NAME_RE.match(t)), None)
        return revisions.design_for(tex)[0] if tex else it.get("design") or ""

    def _item_view(self, it: dict, p: project.Project | None = None) -> dict:
        p = p or self.project
        d = {k: it.get(k) for k in ("key", "decoration", "design", "element", "name", "color", "part", "source",
                                    "settings", "export")}
        d["design"] = self._item_design(it)
        d["slot"] = assembly.slot_for_design(d["design"], it.get("name"))
        d["color_code"] = self._color_by_name.get(_color_key(it.get("color") or ""))
        d["state"] = p.state(it)
        d["label"] = self._part_label(d["design"] or None)
        d["textures"] = [self._tex_item(f) for f in it["textures"] if f in self._dirs]
        d["missing_textures"] = [f for f in it["textures"] if f not in self._dirs]
        # the LDraw part the library has for it ("" none), when known: the page asks for the rest
        return self._with_ldraw([d])[0]

    def _project_view(self, p: project.Project) -> dict:
        with p.lock:
            return {"folder": p.folder, "name": p.name, "kind": p.kind, "sku": p.sku, "parts_dir": p.parts_dir,
                    "sources": p.data["sources"], "counts": p.counts(),
                    "items": [self._item_view(it, p) for it in p.items],
                    "unfetched": self._unfetched_view(p), "assembly": p.assembly}

    def _unfetched_view(self, p: project.Project) -> list[dict]:
        """A set's printed parts not fetched yet, as items with no textures ("fetch": the Builder app's key)."""
        return self._with_ldraw([{"key": project.UNFETCHED + e["key"], "fetch": e["key"], "state": "todo", "textures": [],
                                  "missing_textures": [], **{k: e.get(k, "") for k in ("element", "name", "color", "part")}}
                                 for e in p.unfetched()])

    def api_project(self, q=None):
        """The open project; with a folder, that one, which stays unopened."""
        folder = ((q or {}).get("folder") or [""])[0]
        p = self._project(folder) if folder else self.project
        return {"project": self._project_view(p) if p else None, "recent": project.recent()}

    # -- home: the single parts and every project as a card -------------------
    def _card(self, folder: str) -> dict | None:
        """A project as a card: its parts with only what the card and the search need. Read again
        only when its file changed (settings with drawn outlines can be megabytes)."""
        path = os.path.join(folder, project.FILE)
        try:
            st = os.stat(path)
            stamp = (st.st_mtime_ns, st.st_size)
            if self._cards.get(folder, (None,))[0] != stamp:
                p = project.Project.open(folder)
                rows = []
                for it in p.items:
                    tex = next((t for t in it["textures"] if "_Front_" in t), it["textures"][0] if it["textures"] else "")
                    rows.append({**{k: it.get(k) or "" for k in ("key", "name", "color", "element", "decoration", "part")},
                                 "design": it.get("design") or "", "tex": tex, "state": p.state(it),
                                 "file": p.export_path(it) if it.get("export") else ""})
                self._cards[folder] = (stamp, p, rows)
        except (OSError, ValueError, KeyError) as e:
            print(f"Project {folder} left out: {e}")
            return None
        _, p, rows = self._cards[folder]
        items = []
        for r in rows:
            r = dict(r)
            file = r.pop("file")
            if r["state"] in ("done", "outdated", "missing"):  # the .dat may have gone since, or come back
                r["state"] = "missing" if not os.path.isfile(file) else r["state"] if r["state"] != "missing" else "done"
            if r["tex"] not in self._dirs:
                r["tex"] = ""
            r["name"] = r["name"] or self._part_label(r["design"] or None)
            items.append(r)
        return {"folder": p.folder, "name": p.name, "kind": p.kind, "sku": p.sku,
                "items": self._with_ldraw(items) + self._unfetched_view(p)}

    def api_home(self, _q=None):
        one = project.singles()
        return {"singles": self._card(one.folder) if one else None,
                "sets": [c for c in map(self._card, project.listed()) if c], "textures": len(self._files),
                "moved": getattr(self, "moved", 0), "earlier": project.looked_for_earlier()}

    def api_home_earlier(self, body):
        """Put work from before the home page on it: projects not listed, and .dat files saved without
        a project, as single parts. Once by itself (where projects and parts were kept), or from
        {folder}. Files stay where they are. Returns the home page with found: {projects, parts}."""
        from .. import earlier
        folder = str(body.get("folder") or "")
        known = project.known()
        if folder:
            where, saved = [folder], [folder]
        else:
            out = config.get("out_dir") or ""
            where = [os.path.dirname(p) for p in known] + [self.prefs().get("tex2ldraw.projectsDir", ""), config.projects_dir(), config.work_dir(), out]
            saved = [config.work_dir(), out]  # parts were saved right in the work folder up to 0.34.0
        where = [w for w in dict.fromkeys(where) if w and os.path.isdir(w)]
        if folder:  # asked for: also one taken off the list
            known = project.listed() + [p for p in known if project.is_singles(p)]
        new = [p for p in earlier.projects(where) if not any(project._same(p, k) for k in known)
               and not project.is_singles(p)]
        for p in new:
            project.relist(p, len(project.listed()))
        have = {it["key"] for f in project.listed() for it in (self._card(f) or {"items": []})["items"]
                if it["state"] != "todo"}  # saved in a project already
        found = {}
        for w in saved:
            if w and os.path.isdir(w):
                found.update({k: f for k, f in earlier.parts(w, self._files).items() if k not in have})
        keys, problem = [], ""
        try:
            keys = self._project(project.singles(create=True).folder).link(found) if found else []
        except project.Unreachable as e:  # the projects are on the list; the parts are looked for again next time
            problem = str(e)
        # a save folder that isn't there now may be on a drive that isn't connected: looked in next time
        out = config.get("out_dir")
        away = os.path.normpath(out) != os.path.normpath(config.defaults()["out_dir"]) and not os.path.isdir(out)
        if not folder and not problem and not away:
            project.looked_for_earlier(done=True)
        return {**self.api_home(), "found": {"projects": len(new), "parts": len(keys), "problem": problem}}

    def _open(self, p: project.Project) -> dict:
        self.project = p
        project.remember(p.folder)
        return self.api_project()

    def api_home_singles(self, _body=None):
        """Open the single parts, made at the first one."""
        return self._open(self._project(project.singles(create=True).folder))

    def api_home_set(self, body):
        """Add a set ({sku}): its own project with the list of every printed part it has, opened.
        A set added before is that project again, with the work done in it. No question where it goes:
        a new one is always under projects_dir."""
        sku = str(body.get("sku") or "").strip()
        listing = self._set_listing(sku)
        folder = project.find_set(sku)
        if not folder:
            name = f"{sku} {builder_app.catalog().sets.get(sku, {}).get('name', '')}".strip()
            folder = project.free_folder(config.projects_dir(), name)
            project.Project.open(folder, create=True, name=name)
        p = self._project(folder)
        p.set_listing(sku, listing)
        return self._open(p)

    def api_home_new(self, body):
        """Make a project of one's own ({name}) in the projects folder, opened."""
        name = str(body.get("name") or "").strip()
        if not name:
            raise ValueError("Give the project a name")
        return self._open(project.Project.open(project.free_folder(config.projects_dir(), name), create=True, name=name))

    @staticmethod
    def _set_listing(sku: str) -> list[dict]:
        """Every printed element and sticker sheet of a set, as Project.set_listing keeps them."""
        cat, out = builder_app.catalog(), []
        for e in builder_app.set_elements(sku):
            if e.decorated:
                out.append((builder_app.element_dict(e, cat), {t for pt in e.parts for t, _, _ in pt.decoration}))
        for sh in builder_app.set_stickers(sku):
            out.append((builder_app.sheet_dict(sh, cat), {st.texture for st in sh.stickers}))
        return [{"key": d["key"], "pieces": sorted({project.piece_key(f"{t}.png") for t in tex}),
                 **{k: d.get(k) or "" for k in ("element", "name", "color", "part")}} for d, tex in out if tex]

    def api_home_unlist(self, body):
        """Take a set or project ({folder}) off the home page. Its folder and files stay."""
        folder = os.path.abspath(body["folder"])
        at = project.unlist(folder)
        was_open = bool(self.project and project._same(self.project.folder, folder))
        if was_open:
            self.project = None
        return {"at": at, "was_open": was_open, **self.api_home()}

    def api_home_relist(self, body):
        project.relist(os.path.abspath(body["folder"]), int(body.get("at") or 0))
        return self.api_home()

    def api_project_assembly(self, body):
        """Store which piece (or plain part) fills each minifig slot ({assembly: {slot: ...}})."""
        asm = {s: v for s, v in (body.get("assembly") or {}).items() if s in assembly.BY_ID}
        return {"assembly": self._project().set_assembly(asm)}

    def api_project_open(self, body):
        """Open the project in a folder ({path}); with create, start one there when it has none.
        With create and a name, the project gets a folder of that name inside path."""
        path, name = (body.get("path") or "").strip(), (body.get("name") or "").strip()
        if not path:
            raise ValueError("no folder given")
        create = bool(body.get("create"))
        if create and name:
            path = os.path.join(path, project.folder_name(name))
        return self._open(project.Project.open(path, create=create, name=name if create else ""))

    def api_project_close(self, _body):
        self.project = None
        project.remember(None)
        return self.api_project()

    def api_project_item(self, body):
        """Store a part's settings and/or status ({key, folder?, settings?, status?}), in the project in
        folder, open or not. A save meant for a part removed from it is dropped: {"stale": true}."""
        try:
            p = self._project(body.get("folder") or "")
        except FileNotFoundError:  # its folder was moved or deleted meanwhile
            return {"stale": True}
        if not any(it["key"] == body["key"] for it in p.items):
            return {"stale": True}
        it = p.update(body["key"], settings=body.get("settings"), status=body.get("status"))
        return {"item": self._item_view(it, p), "counts": p.counts()}

    def api_project_add(self, body):
        """Add textures from the library ({textures}): every printed face of their pieces. Returns the
        project with added (the new pieces) and keys (all of them)."""
        p = self._project()
        keys = {project.piece_key(f) for f in body.get("textures") or []}
        tex = {f for f in self._files if project.piece_key(f) in keys}
        added = p.add_textures(sorted(tex))
        return {**self.api_project(), "added": added, "keys": sorted({project.piece_key(f) for f in tex})}

    def api_project_refetch(self, body):
        """The textures project parts name that are not found ({keys}, else every part): the folders
        read again (a download may have finished since), then each part still missing one fetched
        again from the LEGO Builder app, a print by its decoration and a sticker by its set's sheet.
        Returns the project with fetched (parts that have every texture now) and errors."""
        p = self._project(body.get("folder") or "")
        self.reload()
        want = set(body.get("keys") or [])
        lacking = lambda: [it for it in p.items if (not want or it["key"] in want)  # noqa: E731
                           and any(f not in self._dirs for f in it["textures"])]
        todo, errors, done = lacking(), [], set()
        sheets: dict = {}
        for it in todo:
            what = it.get("name") or it["key"]
            try:
                if str(it.get("design") or "").startswith("sticker-"):
                    sku, element = str(it.get("source") or ""), str(it.get("element") or "")
                    if (sku, element) in done:
                        continue
                    if sku not in sheets:
                        sheets[sku] = builder_app.set_stickers(sku) if sku else []
                    sheet = next((s for s in sheets[sku] if s.element == element), None)
                    if not sheet:
                        raise LookupError(f"sticker sheet {element} is not in set {sku or '(none)'}'s instructions")
                    r = builder_app.import_sticker_sheet(sku, sheet, overwrite=True, hosts=False)
                    if r.get("errors") and not r.get("textures"):
                        raise RuntimeError("; ".join(r["errors"]))
                    done.add((sku, element))
                elif it.get("decoration"):
                    if it["decoration"] in done:
                        continue
                    builder_app.import_decoration(it["decoration"], overwrite=True)
                    done.add(it["decoration"])
                else:
                    raise LookupError("it names no decoration or sticker sheet to fetch")
            except Exception as e:  # noqa: BLE001 - offline, or gone from the Builder app
                errors.append(f"{what}: {type(e).__name__}: {e}")
        self.reload()
        still = {it["key"] for it in lacking()}
        return {"project": self._project_view(p), "recent": project.recent(), "fetched": len([it for it in todo if it["key"] not in still]),
                "missing": len(still), "errors": errors}

    def api_project_remove(self, body):
        """Take parts ({keys, folder?}) off a project's list; their files and settings are kept."""
        p = self._project(body.get("folder") or "")
        p.remove(body.get("keys") or [])
        return {"project": self._project_view(p), "recent": project.recent()}

    def api_project_restore(self, body):
        """Put parts taken off the list back ({keys, folder?}), with their settings."""
        p = self._project(body.get("folder") or "")
        p.restore(body.get("keys") or [])
        return {"project": self._project_view(p), "recent": project.recent()}

    # -- LEGO Builder app ----------------------------------------------------
    def api_builder_sets(self, q):
        """Sets with 3D instructions whose number, name, theme or year has every word searched for,
        newest first, then the sets that have them in what the part index knows is in them
        (element names and numbers, decorations, parts)."""
        terms = q.get("q", [""])[0].lower().split()
        names = builder_app.catalog().sets
        contents = builder_app.set_words(wait=False) if terms else {}
        own, inside = [], []
        for k in builder_app.skus():
            info = names.get(k, {})
            head = f"{k} {info.get('name', '')} {info.get('theme', '')} {info.get('year', '')}".lower()
            if all(t in head for t in terms):
                own.append({"sku": k, **info})
            elif contents and all(builder_app.term_hit(t, head, contents.get(k, "")) for t in terms):
                inside.append({"sku": k, **info})
        for found in (own, inside):
            found.sort(key=lambda r: (str(r.get("year", "")), r["sku"]), reverse=True)
        found = own + inside
        return {"total": len(found), "items": found[:500], "fetched": builder_app.set_list().get("fetched", 0)}

    def api_builder_refresh(self, _body):
        """Download the set list from the API again; it is kept (in the repo too) until the next refresh."""
        r = builder_app.refresh_sets()
        return {"fetched": r["fetched"], "total": len(r["skus"]), "saved": r["saved"]}

    def api_builder_model(self, body):
        """Rebuild a set ({sku, ldr}) as an LDraw model with set_model, in the background: {"job": id}
        to follow with /api/builder/job; the result is each file with its report. The folder is shown."""
        if not config.developer():
            raise PermissionError("This copy of Tex2LDraw can't save whole sets as LDraw models")
        from .. import set_model
        sku = str(body.get("sku") or "").strip()
        flat = bool(body.get("ldr"))

        def work(job):
            def log(msg):
                if job["cancel"]:
                    raise progress.Cancelled()
                job["label"] = msg
            job["stopping"] = "Stopping after this print…"
            out_dir = os.path.abspath(set_model.default_out_dir())
            done = set_model.convert_set(sku, out_dir, flat, log=log)
            if done:
                _reveal(done[0]["path"])
            return {"files": done, "folder": out_dir}
        return self._start_job(work)

    def api_builder_booklets(self, q):
        """The set's PDF instructions from LEGO's instructions page: {"page", "items": [{name, size, url}]}.
        When the page can't be read, no items: the page link still works."""
        import urllib.error
        sku = q.get("sku", [""])[0].strip()
        try:
            return builder_app.booklets(sku)
        except (urllib.error.URLError, OSError, TimeoutError, lego.Unavailable):
            return {"page": builder_app.BI_PAGE.format(sku=sku), "items": []}

    @staticmethod
    def api_builder_open(body):
        """Open a page about a part or set ({url}) in the system's browser: LEGO's, Rebrickable's,
        BrickLink's, Brickset's or LDraw's Parts Tracker's, no other site."""
        import webbrowser
        url = str(body.get("url") or "")
        if not re.match(r"https://(www\.lego\.com|rebrickable\.com|www\.bricklink\.com|brickset\.com|library\.ldraw\.org)/", url):
            raise ValueError("Only pages of LEGO, Rebrickable, BrickLink, Brickset and LDraw.org open from here")
        webbrowser.open(url)
        return {"ok": True}

    def api_builder_parts(self, q):
        sku = q.get("sku", [""])[0].strip()
        info = builder_app.instructions(sku)
        if not info:
            return {"sku": sku, "available": False, "items": []}
        cat = builder_app.catalog()
        items = []
        for e in builder_app.set_elements(sku):
            d = builder_app.element_dict(e, cat)
            d["have"] = self._have_element(e)
            items.append(d)
        for sh in builder_app.set_stickers(sku):
            d = builder_app.sheet_dict(sh, cat)
            d["have"] = builder_app.sheet_have(sh)
            items.append(d)
        folder = project.find_set(sku)
        if folder:  # added before: which of its parts are there already
            have = {it["key"] for it in self._project(folder).items}
            inside = {e["key"] for e in self._set_listing(sku) if have & set(e["pieces"])}
            for d in items:
                d["added"] = d["key"] in inside
        listed = bool(folder) and any(project._same(folder, f) for f in project.listed())
        return {"sku": sku, "available": True, "listed": listed, **cat.sets.get(sku, {}), "items": self._with_ldraw(items)}

    def api_builder_partsearch(self, q):
        """Designs in the part index by number or name (with a print, plain or either, as the
        Printed filter says), and how much of the set list it covers."""
        found = builder_app.search_moulds(q.get("q", [""])[0], q.get("printed", ["all"])[0])
        return {"total": len(found), "items": found[:500], "indexed": len(builder_app.indexed_skus() & set(builder_app.skus())),
                "sets": len(builder_app.skus())}

    def api_builder_part(self, q):
        """Every element of a design in the index (each colour and print, with the sets it is in),
        then Rebrickable's prints of it that no indexed set has, then textures on disk for it that
        are in neither. A print is "have" when its decoration's textures are in a texture folder.
        q: the part search's words; then only the versions that have them all (every version
        when they are in the design's own number or name), and "total" counts them all."""
        mould = q.get("mould", [""])[0].strip()
        terms = q.get("q", [""])[0].lower().split()
        cat = builder_app.catalog()
        items, decos, parts, elements = [], set(), set(), set()
        names = builder_app.set_list().get("sets", {})
        set_names = {s: (info.get("name") or "").lower() for s, info in cat.sets.items()} if terms else {}
        mname = builder_app.mould_name(mould)
        head = f"{mould} {mname}".lower()
        hit = lambda more: not terms or builder_app.matches(terms, head, more.lower())  # noqa: E731
        total = 0
        for ie in builder_app.mould_elements(mould):
            e = ie.el
            decos.add(e.decoration)
            elements.add(e.element)
            total += 1
            if terms and not hit(builder_app.element_words(ie, cat.elements, set_names)):
                continue
            d = builder_app.element_dict(e, cat)
            sets = sorted(ie.sets, key=lambda s: names.get(s, {}).get("year", ""), reverse=True)
            d.update(builder=True, count=sum(ie.sets.values()), sets=sets[:50], nsets=len(sets),
                     have=(e.decoration in self._decos) if e.decorated else self._have_element(e))
            items.append(d)
        # every version's part, shown or not, so Rebrickable's prints the index has are left out
        parts = {cat.elements.get(ie.el.element, {}).get("part") for ie in builder_app.mould_elements(mould)} - {None, ""}
        for p in builder_app.rebrickable_prints(mould, parts):
            if p["part"] in parts or elements & set(p["elements"]):
                continue
            total += 1
            if terms and not hit(" ".join([p["part"], p["name"], *p["elements"]])):
                continue
            items.append({"key": f"rb:{p['part']}", "rb": True, "decorated": True, "have": False,
                          "element": p["elements"][0] if p["elements"] else "", "part": p["part"],
                          "name": p["name"], "parts": [], "decoration": "", "sets": [], "nsets": 0, "count": 0})
        sup = builder_app.super_design(mould)
        for deco, by_design in sorted(self._decos.items()):
            if deco not in decos and sup in by_design:
                files = sorted(f for fs in by_design.values() for f in fs)
                total += 1
                if terms and not hit(" ".join([deco, *files, *(self._search_text().get(f, "") for f in files)])):
                    continue
                items.append({"key": f"tex:{deco}", "tex": True, "decorated": True, "have": True, "decoration": deco,
                              "files": files, "name": f"Decoration {deco}", "parts": [], "sets": [], "nsets": 0,
                              "count": 0, "element": ""})
        return {"mould": mould, "name": mname, "total": total, "items": self._with_ldraw(items)}

    def api_builder_index(self, body):
        """Index the sets the part index lacks (new ones after a refresh), in the background."""
        def work(job):
            def step(i, n, sku):
                job.update(done=i, total=n, label=f"Reading set {sku}")
            n = builder_app.crawl(step=step, cancelled=lambda: job["cancel"])
            return {"indexed": n, "total": len(builder_app.indexed_skus())}
        return self._start_job(work)

    @staticmethod
    def api_builder_ldraw(body):
        """{part: LDraw part or ""} for the Builder list, asked for after it shows: Rebrickable's
        LDraw ids when connected (one request per 100 parts, then cached), else the shipped
        snapshot, a same-name file and the library's own Rebrickable keywords. {"fresh": true}
        (a set opened) asks Rebrickable about every part again and works each one out anew.
        "near" in the answer: {part: rebrickable.near_part} for those LDraw may have under another number."""
        parts = sorted({str(p) for p in body.get("parts") or [] if p})
        fresh = bool(body.get("fresh"))
        known = {} if fresh else builder_app.ldraw_parts()
        todo = [p for p in parts if p not in known]
        try:
            rebrickable.prefetch(todo, fresh=fresh)
        except Exception as e:  # noqa: BLE001 - offline or refused key: the rest still answers
            print(f"Rebrickable lookup failed: {e}")
        found = {p: rebrickable.library_part(p) or "" for p in todo}
        builder_app.remember_ldraw(found)
        out = {p: known.get(p, found.get(p, "")) for p in parts}
        return {**out, "near": {p: n for p in parts if not out[p] and (n := rebrickable.near_part(p))}}

    def _have_element(self, e) -> bool:
        """Every mould's OBJ and every decoration texture of the element is already on disk."""
        from ..geomdump import obj_path
        return all(obj_path(pt.design) for pt in e.parts) and all(
            f"{t}.png" in self._dirs for pt in e.parts for t, _, _ in pt.decoration)

    def _start_job(self, work):
        """Run work(job) on a thread, reporting through /api/builder/job: {"job": id}."""
        job = {"id": hashlib.sha1(os.urandom(8)).hexdigest()[:12], "done": 0, "total": 0, "label": "Starting…",
               "finished": False, "result": None, "error": None, "cancel": False}
        with self._lock:
            # forget old ones; one that ended just now may not have been asked about yet (two fits at once)
            self._jobs = {k: j for k, j in self._jobs.items() if not j["finished"] or time.time() - j["ended"] < 60}
            self._jobs[job["id"]] = job

        def run():
            try:
                job["result"] = work(job)
            except progress.Cancelled:
                job["error"], job["cancelled"] = "Cancelled", True
            except Exception as e:
                traceback.print_exc()
                errlog.error(e, "job", job.get("label") or "")
                job["error"] = errlog.message(e)
            finally:
                job["ended"] = time.time()
                job["finished"] = True
        threading.Thread(target=run, daemon=True).start()
        return {"job": job["id"]}

    def api_builder_fetch(self, body):
        """Start fetching selected elements of a set ({sku, keys}), or one part by id ({design, deco},
        "id;rev" or newest), in the background: {"job": id} to follow with /api/builder/job."""
        return self._start_job(lambda job: self._builder_fetch(body, job))

    def api_builder_job(self, q):
        """How far a fetch is: {done, total, label, finished, result | error}."""
        job = self._jobs.get(q.get("id", [""])[0])
        if not job:
            raise FileNotFoundError("no such fetch")
        return {k: v for k, v in job.items() if k != "cancel"}

    def api_builder_cancel(self, body):
        """Stop a fetch after the element it is on; what was fetched so far is kept."""
        job = self._jobs.get(body.get("id", ""))
        if job:
            job["cancel"] = True
            job["label"] = job.get("stopping", "Stopping after this part…")
        return {"ok": bool(job)}

    def _fetch_moulds_of(self, r, overwrite, studs, job):
        """A decoration fetched on its own is no use without the mould it goes on: fetch each
        one its textures name that no OBJ or built-in part covers yet."""
        from .. import autoparts
        for g in sorted({m.group(3) for t in r["textures"] if (m := NAME_RE.match(t))}):
            if g in TILES or g in CURVED_PARTS or self._auto(g):
                continue
            for stem in autoparts.obj_stems(g):
                job["label"] = f"Mould {stem}"
                try:
                    r["bricks"].append(builder_app.import_brick(stem, "", overwrite, studs))
                    break
                except LookupError:
                    continue
            else:
                r["errors"].append(f"no mould for design {g} in the Builder app")

    def _builder_fetch(self, body, job):
        overwrite, studs = bool(body.get("overwrite")), body.get("studs", True)
        if body.get("design") or body.get("deco"):
            design, rev = builder_app.split_rev(str(body.get("design") or "").strip())
            deco, deco_rev = builder_app.split_rev(str(body.get("deco") or "").strip())
            r = {"element": "", "design": design, "decoration": deco, "bricks": [], "textures": [], "errors": []}
            job["total"] = bool(design) + bool(deco)
            try:
                if design:
                    job["label"] = f"Mould {design}"
                    r["bricks"].append(builder_app.import_brick(design, rev, overwrite, studs))
                    job["done"] += 1
                if deco:
                    job["label"] = f"Decoration {deco}"
                    r["textures"] = builder_app.import_decoration(deco, deco_rev, overwrite)
                    job["done"] += 1
                if deco and not design:
                    self._fetch_moulds_of(r, overwrite, studs, job)
            except LookupError as e:
                r["errors"].append(str(e))
            results, infos, source = [r], [{}], None
        else:
            sku, keys = str(body.get("sku", "")), set(body.get("keys") or [])
            cat = builder_app.catalog()
            if body.get("indexed"):  # from the part search: elements of any set, as the index has them
                found = builder_app.indexed_elements()
                els, sheets = [found[k].el for k in body.get("keys") or [] if k in found], []
                sku = sku or next((s for k in keys if k in found for s in found[k].sets), "")
            else:
                job["label"] = f"Reading set {sku}…"
                els = [e for e in builder_app.set_elements(sku) if e.key in keys]
                sheets = [sh for sh in builder_app.set_stickers(sku) if sh.key in keys] if any(
                    k.startswith("sheet:") for k in keys) else []
            infos = [{"element": e.element, **cat.elements.get(e.element, {})} for e in els]
            source = {"sku": sku, "name": cat.sets.get(sku, {}).get("name", "")}
            # elements already on disk are only linked into the project (the project names the
            # textures, it holds no copies), unless they are to be overwritten
            have = {e.key for e in els if not overwrite and self._have_element(e)}
            have |= {sh.key for sh in sheets if not overwrite and builder_app.sheet_have(sh)}
            job["total"] = sum(builder_app.element_steps(e) for e in els if e.key not in have) + sum(
                builder_app.sheet_steps(sh, overwrite) for sh in sheets if sh.key not in have)
            results = []
            for i, (e, info) in enumerate(zip(els, infos)):
                if job["cancel"]:
                    break
                if e.key in have:
                    results.append({"element": e.element, "design": e.design, "decoration": e.decoration,
                                    "bricks": [], "errors": [], "linked": True,
                                    "textures": sorted({f"{t}.png" for pt in e.parts for t, _, _ in pt.decoration})})
                    continue
                name = info.get("name") or e.element or e.design
                started = [job["done"]]  # downloads finished before this one

                def el_step(what, name=name, i=i, started=started):
                    # called before each download: the label names it, done counts the ones before it
                    job.update(label=f"{i + 1} of {len(els)}: {name} ({what})", done=started[0])
                    started[0] += 1
                results.append(builder_app.import_element(e, overwrite, studs, step=el_step))
                job["done"] = started[0]
            infos = infos[:len(results)]
            for i, sh in enumerate(sheets):  # each sticker becomes a piece of its own
                if job["cancel"]:
                    break
                if sh.key in have:
                    r = {"element": sh.element, "sheet": sh.sheet, "design": "", "decoration": "", "bricks": [],
                         "errors": [], "linked": True, "sticker": True,
                         "textures": [f"{st.texture}.png" for st in sh.stickers]}
                else:
                    job["label"] = f"Sticker sheet {i + 1} of {len(sheets)}: {sh.element or sh.sheet}"

                    def sh_step(_what):
                        job["done"] += 1
                    r = builder_app.import_sticker_sheet(sku, sh, overwrite, step=sh_step)
                info = cat.elements.get(sh.element, {})
                results.append(r)
                infos.append({"element": sh.element, "part": info.get("part", ""), "color": "",
                              "name": info.get("name") or f"Sticker sheet {sh.element or sh.sheet}",
                              "design": f"sticker-{sh.element or sh.sheet}"})
            job["cancelled"] = len(results) < len(els) + len(sheets)
        into = self.project if body.get("project", True) else None  # False: Library only
        job["done"], job["label"] = job["total"], "Adding to the project…" if into else "Updating the Library…"
        self.reload()
        added = []
        if into:  # the printed pieces go into the open project
            for r, info in zip(results, infos):
                if r.get("sticker"):  # one piece per sticker, named after its number on the sheet
                    for t in r["textures"]:
                        n = t.rsplit("_", 1)[-1].split(".")[0]
                        added += into.add_textures([t], {**info, "name": f"Sticker {n} of {info['name']}"},
                                                   source, save=False)
                elif r["textures"]:
                    added += into.add_textures(r["textures"], info, source, save=False)
            into.save()
        tex = [f for r in results for f in r["textures"]]
        self._recent = {f for f in tex if f in self._dirs}
        self._fit_later(self._recent)
        return {"results": results, "folder": builder_app.root(), "added": added,
                "keys": list(dict.fromkeys(project.piece_key(f) for f in tex)),
                "first": self._tex_item(tex[0]) if tex else None, "recent": len(self._recent),
                "cancelled": bool(job.get("cancelled"))}

    # -- Lego Digital Designer ------------------------------------------------
    def api_ldd_designs(self, q):
        """Designs with prints in LDD's parts database, by number, name or alias."""
        if not ldd.available():
            return {"available": False, "folder": ldd.db_dir(), "total": 0, "items": []}
        term = q.get("q", [""])[0].strip().lower()
        found = [d for d in ldd.designs().values()
                 if term in d.design or term in d.name.lower() or term in d.title.lower()
                 or any(term in a for a in d.aliases)]
        return {"available": True, "folder": ldd.db_dir(), "total": len(found),
                "items": [ldd.design_dict(d) for d in found[:500]]}

    def api_ldd_decos(self, q):
        """One design's prints, with the surface each goes on."""
        design = q.get("design", [""])[0].strip()
        d = ldd.designs().get(design)
        if d is None:
            raise FileNotFoundError(f"design {design} has no prints in the LDD parts database")
        return {**ldd.design_dict(d), "items": ldd.deco_dicts(d)}

    def api_ldd_import(self, body):
        """Import a design's prints ({design, decos | all}) in the background: {"job": id}."""
        return self._start_job(lambda job: self._ldd_import(body, job))

    def _ldd_import(self, body, job):
        design = str(body.get("design", "")).strip()
        d = ldd.designs().get(design)
        if d is None:
            raise LookupError(f"design {design} has no prints in the LDD parts database")
        decos = None if body.get("all") else [str(x) for x in body.get("decos") or []]
        name = d.title or f"Design {design}"
        job["total"], step = ldd.design_steps(d, decos), [0]

        def progress(what):  # called before each piece of work; done counts the ones before it
            job.update(label=f"{name} ({what})", done=step[0])
            step[0] += 1
        r = ldd.import_design(design, decos, bool(body.get("overwrite")), body.get("studs", True), progress)
        into = self.project if body.get("project", True) else None
        job["done"], job["label"] = job["total"], "Adding to the project…" if into else "Updating the Library…"
        self.reload()
        added = []
        if into and r["textures"]:
            source = {"sku": f"ldd-{design}", "name": f"LDD {name}"}
            moulds, by_deco = {d.design, *d.aliases}, {}
            for t in r["textures"]:
                by_deco.setdefault(os.path.basename(t).split("_", 1)[0], []).append(t)
            # a piece is one print, so each gets its own name rather than the mould's
            for deco, tex in by_deco.items():
                p = ldd.print_part(deco, moulds)
                # the colour and element are the piece's own only when the print came in one
                els = p.get("elements") or []
                one = els[0] if len(els) == 1 else {}
                added += into.add_textures(tex, {"element": one.get("element", ""), "color": one.get("color", ""),
                                                 "name": p.get("name") or name, "part": p.get("part", ""),
                                                 "design": d.id}, source, save=False)
            into.save()
        self._recent = {f for f in r["textures"] if f in self._dirs}
        self._fit_later(self._recent)
        return {"results": [r], "folder": ldd.root(), "added": added, "cancelled": False,
                "keys": list(dict.fromkeys(project.piece_key(f) for f in r["textures"])),
                "first": self._tex_item(r["textures"][0]) if r["textures"] else None, "recent": len(self._recent)}

    def api_photo_straighten(self, body):
        """From a photo, step 1: the part's top straightened by its corners (photo.straighten), the prompt
        for cleaning it up with an image model, and whether there is a key to do that from here."""
        from .. import nanobanana, photo
        x, z = float(body["x"]), float(body["z"])
        flat = photo.straighten(photo.decode(body["data"]), body["corners"], x, z)
        return {"image": photo.data_url(flat), "send": photo.data_url(photo.pad(flat, x, z)[0]),
                "prompt": photo.pad(flat, x, z)[1], "key": nanobanana.status()}

    def api_photo_parts(self, _q):
        """The parts with one flat face for a print, the most printed first, for step 1's list."""
        tiles = [{"part": p, "title": f"Tile {z} x {x}", "x": x, "z": z, "design": d} for d, (p, x, z, _) in TILES.items()]
        heads = [{"part": h, "title": surfaces.HEAD_TYPE_TITLES[h], "x": 1, "z": 1, "design": f"head-{h}", "head": h}
                 for h in ("3626c", "3626b", "28621", "3626a")]
        return tiles + heads + [{"part": p["part"], "title": p["title"], "x": p["x"], "z": p["z"], "face": p["face"],
                         "design": flatparts.PREFIX + p["part"]} for p in flatparts.parts().values()]

    def api_photo_link(self, body):
        """A part by its link or number on rebrickable.com ({link}): what Rebrickable knows of it, the part of
        api_photo_parts to print on ("design", None when there is none) and the LDraw library's own part
        of the same print ("have"), if someone made it already."""
        d = rebrickable.details(str(body.get("link") or ""))
        mould = d["mould"] or re.sub(r"p[a-z]?\w*$", "", d["part"]) or d["part"]
        try:
            ids = (rebrickable.resolve(mould) or {}).get("ldraw") or []
        except (OSError, rebrickable.KeyRefused):
            ids = []
        have = rebrickable.library_part(d["part"]) if d["mould"] else None
        head = next((h for n in (mould, *ids) for h in surfaces.HEAD_TYPES if n == h), "3626c" if mould == "3626" else None)
        return {**d, "design": f"head-{head}" if head else flatparts.match(mould, *ids), "have": have or next(iter(d["ldraw"] if d["mould"] else []), None)}

    def api_photo_page(self, body):
        """Open the part's page on BrickLink or BrickOwl ({site, id}), for more photos of it."""
        import webbrowser
        webbrowser.open(rebrickable.other_page(str(body.get("site")), str(body.get("id"))))
        return {}

    def api_photo_picture(self, body):
        from .. import photo
        return {"data": photo.data_url(photo.decode(base64.b64encode(rebrickable.picture(str(body["url"]))).decode()))}

    def api_photo_head(self, body):
        """A photo of a head ({data}) with the head found in it: {data (made smaller if it was large), pose,
        found, guide (photo_head.guide)}. others ([{data, pose}]): photos of the same head, already in place,
        that this one is matched to. With a pose of its own it is only drawn: {guide, view}."""
        from .. import photo, photo_head
        rgb = photo.decode(body["data"])
        h, w = rgb.shape[:2]
        if body.get("pose"):
            pose = photo_head.checked(body["pose"])
            return {"guide": photo_head.guide(pose, w, h), "view": photo.data_url(photo_head.join([(rgb, pose)], size=256)[0])}
        k = photo.MAX_SIDE / max(h, w)
        if k < 1:
            import cv2
            rgb = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            h, w = rgb.shape[:2]
        pose, off = photo_head.find(rgb)
        found = off < photo_head.FOUND
        if found:
            others = [(photo.decode(p["data"]), photo_head.checked(p["pose"])) for p in (body.get("others") or [])[:photo_head.MOST]]
            if others:
                pose = photo_head.match(rgb, pose, others)
            else:
                pose["turn"] = photo_head.guess_turn(rgb, pose)
        else:
            pose = photo_head.start(w, h)
        return {"data": photo.data_url(rgb), "pose": pose, "found": found, "guide": photo_head.guide(pose, w, h),
                "view": photo.data_url(photo_head.join([(rgb, pose)], size=256)[0])}

    def api_photo_unroll(self, body):
        """Step 1 for a head: its photos ([{data, pose}]) unrolled into one picture. As api_photo_straighten,
        with the share of the front none of them shows (unseen). look: only that and a small picture."""
        from .. import nanobanana, photo, photo_head
        photos = [(photo.decode(p["data"]), photo_head.checked(p["pose"])) for p in body["photos"][:photo_head.MOST]]
        small = bool(body.get("look"))
        flat, unseen = photo_head.join(photos, bool(body.get("mirror")), 256 if small else photo_head.SIZE)
        url = photo.data_url(flat)
        if small:
            return {"image": url, "unseen": unseen}
        return {"image": url, "send": url, "prompt": photo.HEAD_PROMPT, "key": nanobanana.status(), "unseen": unseen}

    def api_photo_part(self, body):
        """The part ready to print on: its flat face cut out of the LDraw library's file."""
        return {"part": self._part_entry(flatparts.ensure(str(body["part"])).design)}

    def api_photo_copy(self, body):
        """The picture for the image model on the system's clipboard, for windows that may not put it there
        themselves (the app's)."""
        from .. import photo
        shown, _ = photo.pad(photo.decode(body["data"]), float(body["x"]), float(body["z"]))
        photo.to_clipboard(base64.b64decode(photo.data_url(shown).split(",", 1)[1]))
        return {}

    def api_photo_key(self, body):
        """Keep a Gemini API key ({key}) after asking Google whether it is one; {forget: true} drops it."""
        from .. import nanobanana
        key = str(body.pop("key", "") or "").strip()  # taken out, so an error's saved request lacks it
        if body.get("forget"):
            nanobanana.clear_key()
        elif not re.fullmatch(r"[\w.\-]{20,300}", key):
            raise ValueError("That doesn't look like a Gemini API key")
        else:
            nanobanana.validate(key)
            nanobanana.set_key(key)
        return nanobanana.status()

    def api_photo_key_page(self, _body):
        import webbrowser

        from .. import nanobanana
        webbrowser.open(nanobanana.KEY_PAGE)
        return {}

    def api_photo_ai(self, body):
        """Step 2 with a key: the straightened picture sent to Nano Banana, its answer back in the frame."""
        from .. import nanobanana, photo
        x, z = float(body["x"]), float(body["z"])
        sent, prompt = photo.pad(photo.decode(body["data"]), x, z)
        if body.get("head"):
            prompt = photo.HEAD_PROMPT
        got = nanobanana.clean(photo.data_url(sent).split(",", 1)[1], prompt, "%d:%d" % photo.frame(x, z))
        return {"image": photo.data_url(photo.fit(photo.decode(got), x, z))}

    def api_photo_show(self, body):
        """The straightened picture as a file, shown in the file manager to give to an image model."""
        from .. import photo
        stem = re.sub(r"[^\w\-. ]+", "_", os.path.splitext(os.path.basename(body.get("name") or ""))[0]).strip(" .")
        path = os.path.join(self.upload_dir, f"{stem or 'photo'} straightened.png")
        with open(path, "wb") as f:
            shown, _ = photo.pad(photo.decode(body["data"]), float(body["x"]), float(body["z"]))
            f.write(base64.b64decode(photo.data_url(shown).split(",", 1)[1]))
        _reveal(path)
        return {"path": path}

    def api_photo_fit(self, body):
        """Step 2, optional: a cleaned-up picture brought back to the part's proportions."""
        from .. import photo
        return {"image": photo.data_url(photo.fit(photo.decode(body["data"]), float(body["x"]), float(body["z"])))}

    def api_photo_colours(self, body):
        """Step 3: the picture in the colours pointed at (points) only."""
        from .. import photo
        return {"image": photo.data_url(photo.flatten(photo.decode(body["data"]), body["points"]))}

    def api_upload(self, body):
        """Keep an imported image ({data, name}) in autoparts.imported_dir() under its own name, as a
        texture of the Library: a part made from it can go into a project and be opened again.
        The same image again is the same texture; another image of that name gets a suffix."""
        from PIL import Image

        from .. import autoparts
        data = base64.b64decode(body["data"].split(",", 1)[-1])
        if not data.startswith(b"\x89PNG"):  # a JPEG or the like: stored as the PNG its name says
            out = io.BytesIO()
            Image.open(io.BytesIO(data)).save(out, "PNG")
            data = out.getvalue()
        digest = hashlib.sha1(data).hexdigest()
        stem = re.sub(r"[^\w\-. ]+", "_", os.path.splitext(os.path.basename(body.get("name") or ""))[0]).strip(" .")
        stem = stem or "image-" + digest[:8]
        folder = autoparts.imported_dir()
        os.makedirs(folder, exist_ok=True)
        name = stem + ".png"
        have = self._dirs.get(name)
        if have and not (have == folder and self._same_file(os.path.join(folder, name), digest)):
            name = f"{stem}-{digest[:6]}.png"  # a Library texture or another image already has the name
        path = os.path.join(folder, name)
        if not (os.path.isfile(path) and self._same_file(path, digest)):
            with open(path, "wb") as f:
                f.write(data)
        if name not in self._dirs:
            self._dirs[name] = folder
            self._files = sorted(self._dirs)
            self._rows.append((name, name.lower(), NAME_RE.match(name), None))
            self._rows.sort(key=lambda r: r[0])
            self._rows_gen += 1
        return {"ref": name}

    @staticmethod
    def _same_file(path, digest) -> bool:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest() == digest

    def _result(self, body):
        """(path, options, quantised image, mesh result, padding) for one texture."""
        path = self.image_path(body["image"])
        opt = self.options(body.get("options", {}))
        surf, pad = body.get("surface"), (0, 0, 0, 0)
        surface = None
        if surf:
            from PIL import Image
            w, h = Image.open(path).size
            if surf == "sticker":
                info = stickers.find(path)
                if info is None:
                    raise FileNotFoundError(f"{os.path.basename(path)} is not a sticker of a fetched sheet")
                surface, pad = prepare_surface(stickers.surface(info, w, h, bool(body.get("backs", True))), w, h)
            elif surf == "own-sticker":  # your own image as a sticker: its outline from the image
                surface, path = stickers.own_surface(path, stickers.OwnSticker.from_dict(body.get("own")),
                                                     bool(body.get("backs", True)))
                surface, pad = prepare_surface(surface, w, h)
            else:
                surface = surface_for(surf, path, projection=body.get("projection", "lego"),
                                      together=bool(body.get("_together")))
                lay = self._unrolled(path, surface, body) if body.get("unroll") else None
                if lay is not None:  # the print laid out again in one piece per area (unroll.py)
                    path, surface = lay.image, lay.surface
                    w, h = surface.tex_size
                    body["_unroll"] = lay.info()
                    # Move and Scale are in the unrolled print already: the print as placed on the part
                    # and so is the upscale (made from the texture before it was resampled)
                    opt = dataclasses.replace(opt, offset_x=0.0, offset_y=0.0, scale=100.0, scale_y=None, upscale="")
                surface, pad = prepare_surface(surface, w, h)
        q, res = self._mesh(path, opt, surface, pad, body.get("vectors"))
        return path, opt, q, res, pad

    @staticmethod
    def _unrolled(path: str, surface, body):
        """The unrolled layout a job asks for ({unroll: {cuts: [[[x, y, z], ...]], reach: LDU of
        the part past the print the pieces take in, patches: true for the part cut into patches by
        direction, or the angle a patch's faces may point off it}}), None when the print has nothing to unroll
        (it then converts in its own layout)."""
        from .. import unroll
        u = body.get("unroll")
        o = body.get("options") or {}
        sx = float(o.get("scale", 100))
        place = (float(o.get("offset_x", 0)), float(o.get("offset_y", 0)), sx,
                 float(o["scale_y"]) if o.get("scale_y") is not None else sx)
        # "mirror" (Mirror print's kept side): the other side laid out as that side's mirror image
        u = u if isinstance(u, dict) else {}
        try:
            reach = float(u.get("reach") or 0)
        except (TypeError, ValueError):
            reach = 0.0
        return unroll.layout(path, surface, u.get("cuts") or [], place, upscale_mode(o.get("upscale")),
                             int(u.get("mirror") or 0), reach, u.get("patches") or 0)

    def api_unrollcarry(self, body):
        """Points of one unrolled layout (its px, [[x, y], ...]) to another of the same print:
        {image, surface, projection, options, from: unroll, to: unroll, points} -> {points}, each
        on the triangle of the part it was on. For edits made before the layout was changed
        (its reach): they stay where they are on the part."""
        from .. import unroll
        path = self.image_path(body["image"])
        surface = surface_for(body["surface"], path, projection=body.get("projection", "lego"))
        a = self._unrolled(path, surface, {**body, "unroll": body.get("from") or {}})
        b = self._unrolled(path, surface, {**body, "unroll": body.get("to") or {}})
        points = body.get("points") or []
        if a is None or b is None or not points or a.key == b.key:
            return {"points": points}
        return {"points": np.round(unroll.carry_points(points, a.new_px, b.new_px), 3).tolist()}

    def _held_spec(self, body):
        """(part spec, texture path) for a print on a fitted part, or (None, None)."""
        kind = (body.get("surface") or "").rpartition("-")[0]
        spec = lego_parts.BY_KIND.get(kind)
        try:
            return (spec, self.image_path(body["image"])) if spec else (None, None)
        except (OSError, KeyError):
            return None, None

    def _held_back(self, body) -> dict | None:
        """What of the print falls on the part's subfiles without patternable surfaces, where it is
        cut off (patternable.held_back): {area, files: [{sub, title, polys, nested, area}], tris: the
        polygons' triangles in the part's frame, for marking them}; None when nothing does."""
        from .. import patternable
        spec, path = self._held_spec(body)
        try:
            h = patternable.held_back(spec, path) if spec else None
        except Exception as e:  # noqa: BLE001 - a warning only: never in the way of the conversion
            errlog.error(e, "", "patternable.held_back")
            return None
        if not h or not h["polys"]:
            return None
        tris = [q for p in h["polys"] for q in ([p["poly"]] if len(p["poly"]) == 3 else [p["poly"][[0, 1, 2]], p["poly"][[0, 2, 3]]])]
        return {"area": round(h["area"], 2), "tris": np.round(tris, 3).reshape(len(tris), 9).tolist(),
                "files": [{**f, "area": round(float(f["area"]), 2)} for f in h["files"]]}

    def api_patternable_write(self, body):
        """Write the part's subfiles again with the polygons the print reaches moved to the patternable
        subfile beside them (patternable.adapted), into "<part> adapted base" in the output folder,
        laid out like a library (parts/s): {image, surface, out_dir, author} -> {folder, files,
        moved, left}."""
        from .. import patternable
        spec, path = self._held_spec(body)
        if not spec:
            raise ValueError("This print is on no fitted LDraw part")
        a = patternable.adapted(spec, path, body.get("author") or config.load().get("author", ""))
        if not a or not a["files"]:
            raise ValueError("Nothing to move: " + ("; ".join(sorted({x["why"] for x in a["left"]})) if a else "no print is cut off"))
        folder = os.path.join(body.get("out_dir") or self.out_dir, f"{lego_parts.real_part(spec.part)} adapted base")
        written = []
        for name, text in a["files"].items():
            rel = os.path.join("parts", *re.split(r"[\\/]", name))
            full = os.path.join(folder, rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            written.append(rel.replace(os.sep, "/"))
        return {"folder": os.path.abspath(folder), "files": sorted(written),
                "moved": [{**m, "area": round(float(m["area"]), 2)} for m in a["moved"]], "left": a["left"]}

    def _unroll_hint(self, body) -> dict | None:
        """{islands, areas} when the print would be better unrolled (unroll.suggest) and its unrolled
        layout is sound (Layout.sound), cached per print and surface."""
        from .. import unroll
        surf = body.get("surface") or ""
        if body.get("unroll") or not surf or surf in ("sticker", "own-sticker"):
            return None
        try:
            path = self.image_path(body["image"])
            key = (path, os.path.getmtime(path), surf, body.get("projection", "lego"))
        except (OSError, KeyError):
            return None
        hints = self._hints
        if key not in hints:
            try:
                surface = surface_for(surf, path, projection=body.get("projection", "lego"))
                hint = unroll.suggest(path, surface)
                if hint:  # only where unrolling it works: a print round a whole torso does not lie flat
                    lay = unroll.layout(path, surface)
                    hint = hint if lay is not None and lay.sound else None
                hints[key] = hint
            except (KeyError, ValueError):
                hints[key] = None
            while len(hints) > 64:
                hints.popitem(last=False)
        return hints[key]

    @staticmethod
    def _frame(q, pad, placed=True) -> tuple[float, float, float, float]:
        """(sx, sy, ox, oy): texture px = working px * s - o (the texture without its padding)."""
        h, w = q.source_rgb.shape[:2]
        H, W = q.clusters.shape
        return (w / W, h / H, pad[0], pad[1]) if placed else (w / W, h / H, 0, 0)

    def _mesh(self, path, opt, surface, pad, vectors=None):
        """(quantisation, build_mesh), from hand-edited vectors (in texture px) when there are any.
        The symmetry region choices come in texture px too. Outlines are traced on the texture
        and placed after (pipeline.Placed), except for symmetry and vectors edited before that."""
        vectors = vectors or None
        placed = wants_placed(opt, vectors)
        q = self.quant(path, opt, pad, placed)
        sx, sy, ox, oy = self._frame(q, pad, placed)
        if opt.sym_fix and placed:
            opt = dataclasses.replace(opt, sym_fix=[((x + ox) / sx, (y + oy) / sy, m) for x, y, m in opt.sym_fix])
        if opt.words:
            opt = dataclasses.replace(opt, words=[(t, ((b[0] + ox) / sx, (b[1] + oy) / sy, (b[2] + ox) / sx, (b[3] + oy) / sy), f)
                                                  for t, b, f in opt.words])
        if vectors:
            vectors = map_vectors(vectors, (1 / sx, 1 / sy), (ox / sx, oy / sy))
        return q, build_mesh(q, opt, self.colors, surface, vectors=vectors, pad=pad, placed=placed)

    def _ldu_map(self, body, q, opt, res, pad) -> dict:
        """Where the Vectors view's points (texture px, as the page sends them) land on the part, for
        typing a point's LDraw position: {"m": 3x3, [X, Y, Z] = m @ [px, py, 1]} when the print lies
        on one plane, else {"curved": True}: wrapped round a curved part, a point's LDU position
        moves with the surface it is on, so one map can't say it. It then says how many LDU a
        texture px is across and down where most of the print lies ("scale", the cells' median by
        area), so Circle can make what is round on the part (releases #23), and the flat stretches
        it has ("planes"), where a point's position can still be typed."""
        placed = wants_placed(opt, body.get("vectors") or None)
        P = placed_frame(q, opt, pad, placed)
        vx, vy, vox, voy = res.vec_to_tex
        # texture px -> the outlines' working px -> the frame the faces are made in
        f = P.pt((np.array([[0, 0], [1, 0], [0, 1.0]]) + [vox, voy]) / [vx, vy])
        if res.surface is None:
            xyz = self.placement(body.get("part") or {})[0].map(f, res.work_w, res.work_h)
        else:
            cells = res.surface.cells
            # the same part and placement as last time (an edit to the outlines): the same maps, and
            # the page has them already when it says their key (ldu_key)
            h = hashlib.sha1(np.round(f, 6).tobytes())
            for c in cells:
                for poly, A in (c.pieces or [(c.poly, c.affine)]):
                    h.update(np.asarray(poly, float).tobytes()); h.update(np.asarray(A, float).tobytes())
            key = h.hexdigest()[:16]
            if body.get("ldu_key") == key:
                return {"key": key, "same": True}
            got = self._ldu_cache.get(key)
            if got is None:
                A = (cells[0].pieces[0][1] if cells[0].pieces else cells[0].affine)
                for c in cells:  # flat: every cell's corners where the first cell's map puts them
                    if np.abs(c.points(c.poly) - np.c_[c.poly, np.ones(len(c.poly))] @ A.T).max() > 0.05:
                        got = {"curved": True, "scale": self._px_scale(cells, f), "planes": self._flat_planes(cells, f)}
                        break
                else:
                    xyz = np.c_[f, np.ones(3)] @ A.T
                    got = {"m": np.round(np.c_[xyz[1] - xyz[0], xyz[2] - xyz[0], xyz[0]], 6).tolist()}
                self._ldu_cache[key] = got
                while len(self._ldu_cache) > 8:
                    self._ldu_cache.popitem(last=False)
            return {**got, "key": key}
        return {"m": np.round(np.c_[xyz[1] - xyz[0], xyz[2] - xyz[0], xyz[0]], 6).tolist()}

    @staticmethod
    def _flat_planes(cells, f, keep: float = 0.0, most: int = 4000, tol: float = 0.05) -> list[dict]:
        """The flat stretches of a print on a curved part (the front of a minifig's hips): the cells
        one map puts where they are (within tol LDU, as the flat test), as [{"m": 3x3 like the flat
        map's, "polys": [[[px, py], ...]] in texture px}], the biggest first, none under keep of
        the print's area. Small ones too (a facet of a head's rounded chin): a point there takes
        the map of the facet it is on (releases issue #45)."""
        T = np.linalg.inv(np.c_[f[1] - f[0], f[2] - f[0]])  # frame -> texture px, less f[0]
        groups: list[dict] = []
        GA = np.zeros((64, 3, 3))  # the groups' maps, stacked: one test against them all at once
        total = 0.0
        for c in cells:
            for poly, A in (c.pieces or [(c.poly, c.affine)]):
                poly, A = np.asarray(poly, float), np.asarray(A, float)
                h = np.c_[poly, np.ones(len(poly))]
                area = 0.5 * abs(float(poly[:, 0] @ np.roll(poly[:, 1], -1) - poly[:, 1] @ np.roll(poly[:, 0], -1)))
                total += area
                n = len(groups)
                g = None
                if n:  # the first group whose map puts this piece's corners where its own map does
                    # the corners' mean first: no further off than the farthest corner, so a group
                    # off there by more than tol is off at a corner too
                    near = np.flatnonzero(np.abs((GA[:n] - A) @ h.mean(0)).max(1) <= tol)
                    if len(near):
                        off = np.abs(np.einsum("pj,gij->gpi", h, GA[near] - A)).reshape(len(near), -1).max(1)
                        hit = near[off <= tol]
                        g = groups[hit[0]] if len(hit) else None
                if g is None:
                    g = {"A": A, "polys": [], "area": 0.0}
                    if n == len(GA):
                        GA = np.concatenate([GA, np.zeros_like(GA)])
                    GA[n] = A
                    groups.append(g)
                g["polys"].append(np.round((poly - f[0]) @ T.T, 2).tolist())
                g["area"] += area
        big = sorted((g for g in groups if total and g["area"] >= keep * total), key=lambda g: -g["area"])
        out = []
        for g in big[:most]:
            xyz = np.c_[f, np.ones(3)] @ g["A"].T
            out.append({"m": np.round(np.c_[xyz[1] - xyz[0], xyz[2] - xyz[0], xyz[0]], 6).tolist(), "polys": g["polys"]})
        return out

    @staticmethod
    def _px_scale(cells, f) -> list[float] | None:
        """LDU per texture px [across, down] on a curved part: each cell's (or merged piece's) map
        of the px steps f (origin, +x, +y in the frame), the median weighted by the cell's area."""
        sc, wt = [], []
        for c in cells:
            for poly, A in (c.pieces or [(c.poly, c.affine)]):
                x = np.c_[f, np.ones(3)] @ np.asarray(A).T
                poly = np.asarray(poly, float)
                area = 0.5 * abs(float(poly[:, 0] @ np.roll(poly[:, 1], -1) - poly[:, 1] @ np.roll(poly[:, 0], -1)))
                sc.append([np.linalg.norm(x[1] - x[0]), np.linalg.norm(x[2] - x[0])]); wt.append(area)
        if not sc or not sum(wt):
            return None
        sc, wt = np.asarray(sc), np.asarray(wt)

        def wmedian(v):
            o = np.argsort(v)
            return float(v[o][np.searchsorted(np.cumsum(wt[o]), wt.sum() / 2)])
        return [round(wmedian(sc[:, 0]), 6), round(wmedian(sc[:, 1]), 6)]

    def api_mirrorpx(self, body):
        """Texture px carried across the part's middle in 3D ({image, surface, points: [[x, y]],
        place: the print's placement [x, y, s, sy], which is undone first and done again after):
        each point onto the part's own mesh through its UVs, mirrored across the middle, and back
        to texture px through the UVs where it lands. So a print area laid out anywhere in the
        texture (the left paw) maps onto its counterpart's (the right paw), wherever LEGO put that.
        -> {points, side: -1 / 1 per point (which side of the middle it is on), plane}."""
        from PIL import Image
        from .. import bases, mirror as mm
        from ..geomdump import joined, load_obj, obj_path
        kind, _, face = (body.get("surface") or "").rpartition("-")
        spec = lego_parts.BY_KIND.get(kind)
        obj = next((o for f, o in spec.faces if f.lower() == face), None) if spec else None
        path = obj_path(spec.dump) if obj and spec.dump else None
        if not path:
            raise ValueError("Mirror on part needs the part's own mesh, which this part has none of")
        W, H = Image.open(self.image_path(body["image"])).size
        points = body.get("points") or []
        lay = None
        if body.get("unroll") and points:  # unrolled: the points through the print's own layout and back
            from .. import unroll
            ipath = self.image_path(body["image"])
            lay = self._unrolled(ipath, surface_for(body["surface"], ipath, projection=body.get("projection", "lego")), body)
            if lay is not None:
                points = unroll.carry_points(points, lay.new_px, lay.old_px)
        objs, plane = load_obj(path), None
        base = bases.load(spec.dump)
        if base and base.get("keys") == obj.split("+") and base.get("mirror"):
            objs, info = bases.mirror_objs(objs, base["keys"], base["mirror"])
            plane = next(iter(info.values())).plane
        m = joined(objs, obj)
        plane = mm.plane(m.tris) if plane is None else plane
        out, side = mm.map_px(m.tris, m.uvs, plane, points, (W, H), None if lay is not None else body.get("place"))
        if lay is not None:
            out = unroll.carry_points(out, lay.old_px, lay.new_px)
        return {"points": np.round(out, 3).tolist(), "side": side.tolist(), "plane": plane}

    def api_printsides(self, body):
        """For Mirror print (the build's "mirror_side"): which side of the part's middle (LDraw
        x = 0) the print's facets are on. A convert's body -> {rings: {"-1": [...], "1": [...]}},
        the outlines (texture px, [[x, y], ...] each) of each side's facets together, and side:
        the side most of body["points"] ([[x, y], ...], texture px) are on or nearest to, 0 when
        there are none or as many on each."""
        from shapely.geometry import Point, Polygon
        from shapely.ops import unary_union
        _, _, _, res, _ = self._result(body)
        if res.surface is None:
            raise ValueError("Mirror print is for prints on a part's own mesh")
        tx, ty, tox, toy = res.to_tex
        by = {-1: [], 1: []}
        for c in res.surface.cells:
            poly = np.asarray(c.poly, float)
            x = float(c.points(poly.mean(0)[None])[0][0])
            by[1 if x > 0 else -1].append(Polygon(poly * [tx, ty] - [tox, toy]).buffer(0))
        whole = {sd: unary_union(ps) if ps else Polygon() for sd, ps in by.items()}
        rings = {}
        for sd, u in whole.items():
            u = u.simplify(0.3)
            rings[str(sd)] = [np.round(np.asarray(r.coords, float)[:-1, :2], 1).tolist()
                              for g in getattr(u, "geoms", [u]) if not g.is_empty for r in (g.exterior, *g.interiors)]
        # the side most of the points are on, or nearest to (an outline's points on the print's rim
        # lie a little off the facets)
        votes = 0
        for q in body.get("points") or ([body["point"]] if body.get("point") else []):
            pt = Point(float(q[0]), float(q[1]))
            d = {sd: u.distance(pt) if not u.is_empty else np.inf for sd, u in whole.items()}
            if d[-1] != d[1]:
                votes += -1 if d[-1] < d[1] else 1
        # copies: where the unrolled layout shows each kept piece again, mirrored (unroll.Layout.copies)
        return {"rings": rings, "side": int(np.sign(votes)), "copies": (body.get("_unroll") or {}).get("copies") or []}

    def api_followmesh(self, body):
        """Lines that follow the mesh, laid on it: a convert's body with the edited vectors (their
        lines switched on "mesh": true) -> {paths: {chain index: [[x, y], ...]}}, each the border its
        two colours now have along the part's own edges, a point on each corner, in texture px
        (pipeline.follow_paths). The page puts the lines' points there."""
        if not body.get("vectors"):
            raise ValueError("Follow mesh works on edited outlines")
        _, _, _, res, _ = self._result(body)
        vx, vy, vox, voy = res.vec_to_tex
        to_tex = lambda pts: np.round(np.asarray(pts, float) * [vx, vy] - [vox, voy], 3).tolist()
        return {"paths": {str(i): to_tex(p) for i, p in (res.follow or {}).items()}}

    def api_meshlines(self, body):
        """Find mesh lines: a convert's body with the outlines as they are ("vectors") and "angle"
        (degrees) -> {runs: {chain index: [[k0, k1], ...]}}, the stretches (point k0 to point k1)
        of the lines that run along a crease of the part, where it bends at least that much
        (pipeline.crease_runs): the ones Follow mesh is for. Stretches under three segments, and
        lines that follow the mesh already, are left out."""
        from ..pipeline import CREASE_DEG, crease_runs
        if not body.get("vectors"):
            raise ValueError("Find mesh lines works on the outlines")
        _, _, _, res, _ = self._result(body)
        if res.surface is None or not res.vectors:
            raise ValueError("Find mesh lines is for prints on a part's own mesh")
        vx, vy, vox, voy = res.vec_to_tex
        tx, ty, tox, toy = res.to_tex
        to_frame = lambda p: (np.asarray(p, float) * [vx, vy] - [vox, voy] + [tox, toy]) / [tx, ty]
        chains = res.vectors["chains"]
        angle = min(170.0, max(1.0, float(body.get("angle") or CREASE_DEG)))
        runs = crease_runs(res.surface, chains, to_frame, angle=angle)
        return {"runs": {str(i): [r for r in rs if r[1] - r[0] >= 3]
                         for i, rs in runs.items() if not chains[i].get("mesh") and any(r[1] - r[0] >= 3 for r in rs)}}

    def api_nearest(self, body):
        """The print colour nearest a sampled pixel ({"rgb": [r, g, b]}), snapped the way clustering does.

        Used by the page's eyedropper, so picking a pixel of the artwork names
        the colour the pipeline would have chosen for it.
        """
        from ..palette import snap_color
        rgb = [min(255, max(0, int(v))) for v in list(body.get("rgb") or [0, 0, 0])[:3]]
        cand = candidate_colors(self.colors)
        c = self.colors[snap_color(rgb, cand, lego_inks())]
        return {"code": c.code, "name": c.name.replace("_", " ")}

    def api_convert(self, body):
        path, opt, q, res, pad = self._result(body)
        from PIL import Image
        w, h = Image.open(path).size
        clusters = [{"id": i, "rgb": "#%02X%02X%02X" % tuple(int(v) for v in q.cluster_rgb[i]),
                     "auto": int(q.cluster_codes[i]), "code": opt.remap.get(i, int(q.cluster_codes[i])),
                     "share": float(q.cluster_pixels[i] / max(1, q.clusters.size))}
                    for i in range(len(q.cluster_codes))]
        clear = int((q.clusters < 0).sum())
        if clear:
            clusters.append({"id": -1, "rgb": None, "auto": 16, "code": opt.remap.get(-1, 16),
                             "share": clear / q.clusters.size})
        # Coordinates go back to the original (unpadded) texture px for the preview.
        sx, sy, ox, oy = res.to_tex
        faces = [[f[0], [round(float(v), 2) for p in f[1] for v in (p[0] * sx - ox, p[1] * sy - oy)]] for f in res.faces]
        domain, outline = None, None
        if res.surface is not None:
            domain = res.surface.domain()
            # One ring per separate piece of the printed area (hips: the belt is split by the leg slots).
            outline = [[[round(float(x * sx - ox), 2), round(float(y * sy - oy), 2)] for x, y in g.exterior.coords]
                       for g in getattr(domain, "geoms", [domain]) if g.geom_type == "Polygon"]
        stats = mesh_check(res.faces, res.work_w, res.work_h, domain=domain)
        stats["quads"] = sum(1 for f in res.faces if len(f[1]) == 4)
        stats["triangles"] = stats["faces"] - stats["quads"]
        stats["fallback_regions"] = res.fallback_regions
        stats["prims"] = len(res.prims)
        stats["prim_faces"] = sum(len(p.faces) for p in res.prims)
        sym = None
        if res.symmetry:
            stats["symmetry"] = res.symmetry.summary()
            # where each face ends up, the mirror line and the region choices, for the 2D view
            sym = {"kinds": res.symmetry.kinds, "axis": round(res.symmetry.axis * sx - ox, 3),
                   "fix": [{"x": round(x * sx - ox, 2), "y": round(y * sy - oy, 2), "mode": m}
                           for x, y, m in res.symmetry.fixes]}
        if res.mirror_match is not None:
            stats["mirror_match"] = round(res.mirror_match, 4)
        vx, vy, vox, voy = res.vec_to_tex
        vec = map_vectors(res.vectors, (vx, vy), (-vox, -voy))
        vec["chains"] = [{**c, "pts": np.round(c["pts"], 3).tolist()} for c in vec["chains"]]
        if vec.get("pins"):
            vec["pins"] = np.round(vec["pins"], 3).tolist()
        # The working frame's edges (x0, y0, x1, y1) in texture px, rounded like the vectors: past
        # the texture's own edges when it is padded. vbox: the outlines' outer border, the frame
        # for outlines traced in it (symmetry, older edits), else the texture.
        frame = np.round([0 * sx - ox, 0 * sy - oy, res.work_w * sx - ox, res.work_h * sy - oy], 3).tolist()
        vbox = [0, 0, w, h] if vec.get("space") == "texture" else frame
        return {"width": w, "height": h, "frame": frame, "vbox": vbox, "clusters": clusters,
                "unroll": body.get("_unroll"), "unroll_hint": self._unroll_hint(body),
                "held": self._held_back(body),
                "faces": faces, "stats": stats, "codes": res.codes_used, "outline": outline,
                "vectors": vec, "vector_errors": res.vector_errors, "symmetry": sym,
                "mapping": res.surface.mapping if res.surface is not None else None,
                "ldu": self._ldu_map(body, q, opt, res, pad),
                "text": {"words": res.text, "fonts": list(text_mod.installed()), "more": text_mod.other_fonts()}
                if opt.text or opt.words else None,
                "auto_count": q.auto_count, "max_count": q.max_count}

    def _item_for(self, key):
        try:
            return self.project.item(key) if key and self.project else None
        except KeyError:
            return None

    def _header(self, body, base_part: str | None = None) -> PartHeader:
        """The header of a save/preview request: the panel's fields (body.header: category,
        keywords, help, history), the remembered author and licence, and the keywords its
        project item knows (the set it came from, its Rebrickable number). A category the
        panel leaves unset is the base part's own."""
        h = body.get("header") or {}
        cfg = config.load()

        def items(v, sep="\n"):
            v = v if isinstance(v, list) else re.split(sep, str(v or ""))
            return [x.strip() for x in v if str(x).strip()]
        words = []
        it = self._item_for(body.get("project_key"))
        if it:
            if it.get("source"):
                words.append(f"Set {re.sub(r'-1$', '', it['source'])}")
            if it.get("part"):
                words.append(f"Rebrickable {it['part']}")
        base_part = lego_parts.real_part(flatparts.real(base_part))
        cat = h.get("category")
        return PartHeader(title=body.get("title") or "", author=body.get("author") or cfg.get("author", ""),
                          username=cfg.get("ldraw_user", ""), license=cfg.get("license") or config.LICENSE,
                          help=items(h.get("help")), keywords=words + items(h.get("keywords"), r"[,\n]"),
                          category=_base_category(base_part) if cat is None else str(cat).strip(),
                          history=items(h.get("history")))

    def _build_part(self, body) -> tuple[str, str, int]:
        """(file name, .dat text, pattern faces) for a save/preview request (see _build)."""
        return self._build(body)[:3]

    def _build(self, body) -> tuple[str, str, int, list[dict]]:
        """(file name, .dat text, pattern faces, the files it needs besides: [{name, kind, text}]).

        body.jobs = [{image, surface, options}] builds one torso/head from its
        sides; otherwise body.image + body.part builds a flat tile. With symmetry
        on, the symmetric half goes into a subpart (symmetry.part_files).
        """
        sub_groups, place, tex_jobs = [], None, []
        main = body.get("main_color")
        main = int(main) if main not in (None, "") else None
        split = self._split_part(body, main)
        if split:
            return split
        if body.get("jobs"):
            from ..autoparts import region_colors
            groups, sides, part, first, colors, facets, drop = [], set(), None, None, {}, [], []
            for job in body["jobs"]:
                path, opt, q, res, job_pad = self._result({**job, "_together": len(body["jobs"]) > 1})
                if not res.symmetry:  # the print as the faces are made from it, for its texture
                    tex_jobs.append((job["surface"].split("-")[1], path, opt, job_pad, res))
                path = self.image_path(job["image"])  # the print itself, also when it was unrolled
                first = first or path
                # a multi-colour mould: each region's own colour where the print leaves the part colour
                regions = region_colors(path)
                colors.update(regions)
                cells = res.surface.cells
                # the part's own faces under the print (merge_close_corners)
                facets += res.surface.extra.get("parents") or [c.points(c.poly) for c in cells]
                side = job["surface"].split("-")[1]
                sides.add(side)
                part = part_for_surface(job["surface"])
                label = f"{side.capitalize()} pattern from {os.path.basename(path)}"
                if res.symmetry:
                    sub, fl = symmetry.side_lines(res, lambda p, c: cells[c].map(p), main)
                    if sub:
                        sub_groups.append((label, sub))
                    if fl:
                        groups.append((label, fl))
                    continue
                keep, extra, gone = lego_parts.collapse_plain(
                    lego_parts.region_faces(res.faces, res.surface, regions, main), res.surface, main)
                drop += gone  # subfiles written as their reference again: their lines out of the base
                keep, prim_lines = plain.collapse(keep, res.surface, main)
                extra = prim_lines + extra
                groups.append((label, face_lines(keep, lambda p, c: cells[c].map(p), main_color=main,
                                                 prims=res.prims) + extra))
            base, default_title = lego_parts.without(base_lines(part, sides, colors, body.get("head_type")), drop), f"{PART_TITLES.get(part, part)} with Pattern"
            from ..autoparts import is_original
            mould = is_original(part)
            if mould:  # the mould's own edge lines go in after the print is in (issue #43)
                base = [line for line in base if not line.startswith(("2 ", "5 "))]
            if not sub_groups:
                # cells meet each other and the plain triangles beside them corner to corner (no cracks)
                closed = close_cracks([lines for _, lines in groups] + [base or []])
                clean = body.get("clean", True)  # the print's corners onto the part's edges (issues #40, #41)
                if clean:
                    try:  # how far a corner may move (issue #42: less for thin lines along the edges)
                        reach = min(max(float(body.get("clean_reach", 0.25)), 0.02), 0.5)
                    except (TypeError, ValueError):
                        reach = 0.25
                    closed = close_cracks(snap_onto_edges(
                        merge_close_corners(closed, facets, reach=reach, hair=min(0.02, reach)), facets, reach=reach))
                closed = drop_plain_corners(closed, facets=facets)
                # flat pairs as quads only with the Merge triangles into quads switch on (releases #55)
                quads = all((job.get("options") or {}).get("quads", True) for job in body["jobs"])
                *fixed, base = join_quads(closed, facets=facets) if clean and quads else closed
                groups = [(label, lines) for (label, _), lines in zip(groups, fixed)]
            # Mirror print: one side's print written once, in a subpart the part draws twice, the
            # second time mirrored (scale -1 in x), so both sides stay the same however it is edited
            keep_side = int(body.get("mirror_side") or 0)
            if keep_side and not sub_groups:
                halves = [(label, *symmetry.mirror_half(lines, keep_side, facets)) for label, lines in groups]
                sub_groups = [(label, sub) for label, sub, _ in halves if sub]
                groups = [(label, stay) for label, _, stay in halves if stay] if sub_groups else groups
            if mould:
                base = (base or []) + self._mould_edges(part, colors, body)
            if part == "3626c" and not body.get("cond_lines"):
                base = (base or []) + head_lines(sides, (base or []) + [l for _, lines in groups for l in lines],
                                                 [l for _, lines in sub_groups for l in lines])
        elif body.get("surface") == "sticker":
            path, opt, q, res, pad = self._result(body)
            info = stickers.find(path)
            name = os.path.basename(body.get("name") or info.name)
            name += "" if name.lower().endswith(".dat") else ".dat"
            cell = res.surface.cells[0]
            tm, pics = self._texmap(body, name, path, opt, pad, res, lambda p, c: cell.map(p), cell.points,
                                    np.asarray(cell.poly, float))
            text, n = stickers.part_text(res.faces, res.surface, info, name=name, main_color=main,
                                         rebrickable=self._rebrickable(info), prims=res.prims,
                                         header=self._header(body), texmap=tm)
            return name, text, n, pics
        elif body.get("surface") == "own-sticker":
            path, opt, q, res, pad = self._result(body)
            # named after your image (path can be its copy with the cut line clear)
            name = os.path.basename(body.get("name") or os.path.splitext(os.path.basename(
                self.image_path(body["image"])))[0])
            name += "" if name.lower().endswith(".dat") else ".dat"
            cell = res.surface.cells[0]
            tm, pics = self._texmap(body, name, path, opt, pad, res, lambda p, c: cell.map(p), cell.points,
                                    np.asarray(cell.poly, float))
            header = self._header(body)
            header.title = header.title or res.surface.extra.get("title", "")
            text, n = stickers.own_part_text(res.faces, res.surface, name=name, main_color=main, prims=res.prims,
                                             header=header, texmap=tm)
            return name, text, n, pics
        else:
            path, opt, q, res, flat_pad = self._result(body)
            first = path
            place, sub = self.placement(body.get("part", {}))
            part = (body.get("part") or {}).get("ldraw")
            if res.symmetry:
                half, fl = symmetry.side_lines(res, symmetry.flat_mapper(res, place), main)
                sub_groups = [("Pattern", half)] if half else []
                groups = [("Pattern", fl)] if fl else []
                base = [f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 {sub}"] if sub else None
            else:
                groups, base = flat_part_groups(res.faces, place, res.work_w, res.work_h,
                                                main_color=main, base_subfile=sub, prims=res.prims)
            default_title = f"Pattern from {os.path.basename(path)}"
        name = os.path.basename(body.get("name") or os.path.splitext(os.path.basename(first))[0] + ".dat")
        if not name.lower().endswith(".dat"):
            name += ".dat"
        if sub_groups:
            out_dir = self._save_dir(body)
            text, n, half = symmetry.part_files(sub_groups, groups, base, name=name, header=self._header(body, part),
                                                out_dir=out_dir,
                                                title=default_title, cond_lines=body.get("cond_lines", False) and bool(
                                                    body.get("jobs")))
            return name, text, n, [half]
        tm, pics = None, []
        if place is not None:  # a flat print: as a texture too, when asked for
            W, H = res.work_w, res.work_h
            tm, pics = self._texmap(body, name, first, opt, flat_pad, res, lambda p, _c: place.map(p, W, H),
                                    lambda p: place.map(np.asarray(p, float), W, H))
        elif tex_jobs and body.get("texmap") and not colors:
            # a print on a part's flat faces: a texture on each (a mould's own colours under the
            # print are not the part colour a texture's clear pixels show, so those have none)
            tm, pics = self._cell_texmaps(name, tex_jobs)
        text, n = part_text(groups, title=default_title, name=name, header=self._header(body, part),
                            base_lines=base, cond_lines=body.get("cond_lines", False), texmap=tm)
        return name, text, n, pics

    @staticmethod
    def _texmap(body, name: str, path: str, opt, pad, res, mapper, at, ring=None):
        """(ldraw_out.Texmap, [the picture's file]) for a flat print saved with body "texmap": the
        print as a texture (LDraw's TEXMAP) on the whole frame, or on a sticker's outline (ring,
        working px), with the faces as its fallback. (None, []) when it is not asked for.
        The picture is the print as placed (moved, scaled and padded), at the texture's own size."""
        if not body.get("texmap"):
            return None, []
        from ..ldraw_out import Texmap
        from ..mesh import _triangulate_polygon
        from shapely.geometry import Polygon
        W, H = float(res.work_w), float(res.work_h)
        if ring is None:
            shapes = [np.array([[0, 0], [W, 0], [W, H], [0, H]])]
        else:
            shapes = [np.asarray(t, float) for t in _triangulate_polygon(Polygon(ring))]
        faces = []
        for q in shapes:  # positive shoelace area in px, as the print's own faces
            x, y = q[:, 0], q[:, 1]
            turn = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
            faces.append((16, q if turn > 0 else q[::-1], 0))
        png = os.path.splitext(name)[0] + ".png"
        tm = Texmap(png, at(np.array([[0, 0], [W, 0], [0, H]])), face_lines(faces, mapper))
        return tm, [App._picture(png, path, opt, pad)]

    @staticmethod
    def _picture(png: str, path: str, opt, pad) -> dict:
        """A TEXMAP's picture as a file of the save: the print as placed (moved, scaled and
        padded), in the textures folder beside the part. At the texture's own size, or with
        Upscale on from the upscaled print (upscale.image, the one the views show): larger and
        cleaner, as the faces are made from it. The frame is the same either way."""
        import io
        from PIL import Image
        from ..pipeline import placed_image
        if opt.upscale:
            from .. import upscale
            try:
                big = upscale.image(path, opt.upscale)
                with Image.open(path) as small, Image.open(big) as im:
                    fx, fy = im.size[0] / small.size[0], im.size[1] / small.size[1]
                # the padding is in the texture's px: as many times larger as the print is
                path, pad = big, tuple(int(round(n * f)) for n, f in zip(pad, (fx, fy, fx, fy)))
            except Exception as e:  # noqa: BLE001 - no upscaler at hand: the print's own size still shows it
                errlog.error(e, "texmap picture", os.path.basename(path))
        rgb, alpha = placed_image(path, opt, pad)
        buf = io.BytesIO()
        Image.fromarray(np.dstack([rgb, alpha]).astype(np.uint8), "RGBA").save(buf, "PNG", optimize=True)
        return {"name": f"textures/{png}", "kind": "texture", "data": buf.getvalue()}

    # A fitted part's print gets textures while it lies on this many flat faces at most: on a
    # curved part every facet would be a block of its own
    FLAT_BLOCKS = 16

    @staticmethod
    def _cell_texmaps(name: str, jobs: list) -> tuple:
        """([ldraw_out.Texmap], [their pictures]) for a part printed through its surface's cells
        (jobs: [(side, the print's file, options, padding, mesh result)]): a block per flat face
        (ldraw_out.cell_texmaps), a picture per printed side. (None, []) when the print follows
        a curve (more than FLAT_BLOCKS blocks)."""
        from ..ldraw_out import cell_texmaps
        stem = os.path.splitext(name)[0]
        maps, pics = [], []
        for side, path, opt, pad, res in jobs:
            png = f"{stem}-{side}.png" if len(jobs) > 1 else f"{stem}.png"
            got = cell_texmaps(res.surface.cells, png, (res.work_w, res.work_h))
            if got:
                maps += got
                pics.append(App._picture(png, path, opt, pad))
        if not maps or len(maps) > App.FLAT_BLOCKS:
            return None, []
        return maps, pics

    @staticmethod
    def _mould_edges(part: str, colors: dict, body) -> list[str]:
        """The edge and conditional lines of a part built from its original geometry, from its
        plain faces as Edger2 adds them (body "edges": the angles, ldraw_out.EdgeAngles)."""
        from ..ldraw_out import EdgeAngles, edge_lines
        faces = [line for line in base_lines(part, set(), colors) if line.startswith(("3 ", "4 "))]
        return edge_lines([faces], EdgeAngles.of(body.get("edges")))[0]

    def _split_part(self, body, main: int | None):
        """_build for a part LDraw lacks whose print covers its plain objects (a multi-colour mould
        built from its original geometry): the clean part, its subfiles and the pattern's, as the
        library makes them (parts_split.py). None when the part is not one of those.
        A mould with a frozen shared base (bases.py) is split along its patches, one colour or more;
        body["_outside"] then counts the print's faces that fall off the base (left out). On a
        symmetric base, a patch whose print is symmetric (parts_split.mirror_score) is written as
        a half drawn twice, and a pair of patches as one drawn again mirrored, unless body
        "mirror_areas" ({patch number: "mirror" | "whole"}) says otherwise or "mirror_prints" is
        false; body["_mirror"] says per patch what was done."""
        from .. import autoparts, bases, parts_split
        from ..geomdump import load_obj, obj_path, object_name
        jobs = body.get("jobs") or []
        if len(jobs) != 1:
            return None
        job = jobs[0]
        m = NAME_RE.match(os.path.basename(job.get("image") or ""))
        design = revisions.design_for(m.group(0))[0] if m else None
        spec = lego_parts.BY_DESIGN.get(design)
        entry = lego_parts.AUTO.get(spec.part) if spec else None
        side = job["surface"].split("-")[1] if "-" in job.get("surface", "") else ""
        obj = next((o for f, o in spec.faces if f.lower() == side), None) if spec else None
        fd = entry["faces"].get(next(f for f, o in spec.faces if o == obj), {}) if entry and obj else {}
        if not entry or not entry.get("original") or not obj or not fd.get("regions"):
            return None
        keys = obj.split("+")
        if not all(autoparts.PLAIN_RE.match(object_name(k)) for k in keys):
            return None
        path, opt, q, res, _ = self._result(job)
        if res.symmetry:
            if not fd.get("base"):
                return None
            # a shared base mirrors in 3D (below), not in the texture
            job = {**job, "options": {**(job.get("options") or {}), "symmetry": False}}
            path, opt, q, res, _ = self._result(job)
        cells = res.surface.cells
        objs = load_obj(obj_path(spec.dump))
        prints = [os.path.join(self._dirs.get(f, self.textures), f) for f, _low, fm, g in self._rows
                  if fm and g == design and fm.group(4).lower() == side]
        base = bases.load(fd.get("base"))
        info = {}
        if base:
            objs, info = bases.mirror_objs(objs, base["keys"], base.get("mirror"))
        regs = parts_split.regions(objs, keys, prints or [path], base)
        where = parts_split.face_region(res.faces, res.surface, regs)
        unprinted = {16} | ({main} if main is not None else set())
        body["_outside"] = sum(1 for f, (_, g) in zip(res.faces, where) if not g and int(f[0]) not in unprinted)
        region_faces, mirrors, plane = [], {}, 0.0
        group_faces = {(r, g): [i for i, w in enumerate(where) if w == (r, g)]
                       for r, reg in enumerate(regs) for g in range(1, len(reg.groups()))}
        if info and body.get("mirror_prints", True):
            mirrors, plane, body["_mirror"] = self._mirror_groups(res, regs, group_faces, base, info, unprinted,
                                                                  body.get("mirror_areas") or {})
        for (r, g), idx in group_faces.items():
            how = mirrors.get((r, g))
            if isinstance(how, tuple):
                continue  # drawn as its mirror image's print
            mine = [res.faces[i] for i in idx]
            if how == "half":  # the master side's cells only (cells never cross the middle)
                mine = [f for f in mine if self._cell_side(cells[f[2]], plane, info) < 0]
            if not any(int(f[0]) not in unprinted for f in mine):
                continue  # nothing printed here: the clean part's subfile stays
            keep, prim_lines = plain.collapse(mine, res.surface, main)
            region_faces.append((r, g, face_lines(keep, lambda p, c: cells[c].map(p), main_color=main,
                                                  prims=None if how else res.prims) + prim_lines))
        name = os.path.basename(body.get("name") or os.path.splitext(os.path.basename(path))[0] + ".dat")
        name += "" if name.lower().endswith(".dat") else ".dat"
        mould = spec.part
        title = PART_TITLES.get(mould, mould)
        header = self._header(body, mould)
        files = parts_split.build(mould, title, name, regs, region_faces, autoparts.region_colors(path), header,
                                  list(entry["common"]), pattern_cond=body.get("cond_lines", False),
                                  angles=EdgeAngles.of(body.get("edges")),
                                  mirrors=mirrors, plane=plane)
        text, _ = part_text([], title=f"{title} with Pattern", name=name, header=header, base_lines=files.refs,
                             cond_lines=False)
        also = ([{"name": files.clean[0], "kind": "clean part", "text": files.clean[1], "faces": 0}]
                + [{"name": n, "kind": "subpart", "text": t, "faces": 0} for n, t in files.subfiles]
                + [{"name": n, "kind": "pattern subpart", "text": t, "faces": 0} for n, t in files.pattern])
        return name, text, files.faces, also

    # -- shared bases (bases.py) ---------------------------------------------
    PATCH_COLORS = (4, 1, 2, 14, 22, 25, 26, 3, 10, 5, 27, 13, 9, 18, 29, 30)  # how the base view shows its patches

    MIRROR_MIN = 0.97  # share of a print that must match its mirror image for it to be mirrored by itself

    @staticmethod
    def _cell_side(cell, plane: float, info: dict) -> int:
        """-1 on the master half of a symmetric base, 1 on the other (mirror.Mirrored.master)."""
        master = next(iter(info.values())).master if info else -1
        x = (np.r_[np.asarray(cell.poly, float).mean(0), 1.0] @ np.asarray(cell.affine, float).T)[0]
        return -1 if (x - plane) * master > 0 else 1

    def _mirror_groups(self, res, regs, group_faces, base, info, unprinted, override) -> tuple[dict, float, list]:
        """({(region, group): "half" | (region, group) it mirrors}, the middle's x, report) for a
        print on a symmetric base: see _split_part."""
        from .. import bases, parts_split
        plane = next(iter(info.values())).plane
        pairs = bases.patch_mirrors(base["patch"], info)
        where = {}  # patch -> (region, group)
        for r, reg in enumerate(regs):
            for j, n in enumerate(reg.patches()):
                where[n] = (r, j + 1)
        cells = res.surface.cells
        printed = lambda idx: any(int(res.faces[i][0]) not in unprinted for i in idx)
        out, report = {}, []
        for n, m in sorted(pairs.items()):
            if n not in where or m not in where or (m != n and m < n):
                continue
            a, b = group_faces.get(where[n], []), group_faces.get(where[m], [])
            if not printed(a) and not printed(b):
                continue
            choice = override.get(str(n)) or override.get(str(m)) or "auto"
            score = parts_split.mirror_score(res.faces, cells, a, b, plane)
            use = choice == "mirror" or (choice == "auto" and score >= self.MIRROR_MIN)
            row = {"area": n, "with": m, "score": round(score, 3), "choice": choice, "mirrored": use}
            if use and m == n:
                out[where[n]] = "half"
            elif use:  # the pair: the master side's patch keeps its print, the other mirrors it
                first = a[0] if a else None
                master_n = n if first is None or self._cell_side(cells[res.faces[first][2]], plane, info) < 0 else m
                other = m if master_n == n else n
                out[where[other]] = where[master_n]
                row["master"] = master_n
            report.append(row)
        return out, plane, report

    def _design_stem(self, design: str) -> str | None:
        from .. import autoparts
        spec = lego_parts.BY_DESIGN.get(design)
        if spec and spec.dump:
            return spec.dump
        return (autoparts.overrides().get(design) or {}).get("stem") or autoparts.obj_stem(design)

    def _family(self, design: str) -> dict | None:
        """A design's family: the prints of its mould (OBJ stem) when the mould is built from its
        original geometry and printed on its plain objects (a whole-part print), else None.
        {stem, face, keys, title, designs, items (project keys), prints [{texture, path, place, item}]}."""
        from .. import autoparts
        from ..geomdump import object_name
        spec = lego_parts.BY_DESIGN.get(design) or autoparts.ensure(design, self._faces.get(design, {}))
        entry = lego_parts.AUTO.get(spec.part) if spec else None
        if not entry or not entry.get("original"):
            return None
        face, obj = next(((f, o) for f, o in spec.faces
                          if all(autoparts.PLAIN_RE.match(object_name(k)) for k in o.split("+"))), (None, None))
        if not face:
            return None
        stem = spec.dump
        items = [it for it in (self.project.items if self.project else [])
                 if it.get("design") and self._design_stem(self._item_design(it)) == stem]
        designs = {design} | {self._item_design(it) for it in items} | {
            d for d, s in lego_parts.BY_DESIGN.items() if s.dump == stem and (lego_parts.AUTO.get(s.part) or {}).get("original")}
        owner = {t: it["key"] for it in items for t in it.get("textures", [])}
        prints = [{"texture": f, "path": os.path.join(self._dirs[f], f), "place": None,  # an atlas print lies on the UVs as it is
                   "item": owner.get(f)}
                  for f, _, m, g in self._rows if m and g in designs and m.group(4).capitalize() == face]
        title = PART_TITLES.get(spec.part, spec.part)
        return {"stem": stem, "face": face, "keys": obj.split("+"), "title": title, "designs": sorted(designs),
                "items": [it["key"] for it in items], "prints": prints, "part": spec.part}

    def _base_summary(self, stem: str) -> dict | None:
        from .. import bases
        b = bases.load(stem)
        if not b:
            return None
        n = max((max(v) for v in b["patch"].values() if v), default=-1) + 1
        return {"patches": n, "frozen": b.get("frozen"), "share": b.get("share"), "auto": b.get("auto", False),
                "prints": [p["texture"] for p in b.get("prints", []) if p.get("used", True)],
                "speck_px": b.get("speck_px"), "speck_share": b.get("speck_share", 0.0),  # 0: made before the share rule
                "edits": b.get("edits") or {}, "mirror": b.get("mirror"),
                "unused": [p["texture"] for p in b.get("prints", []) if not p.get("used", True)]}

    def api_families(self, _q=None):
        """The open project's families (see _family: one print of a mould is enough), with their bases."""
        if not self.project:
            return {"families": []}
        by_stem: dict = {}
        for it in self.project.items:
            d = self._item_design(it) if it.get("design") else None
            stem = self._design_stem(d) if d and not d.startswith("sticker-") else None  # a sticker has no mould
            if stem:
                by_stem.setdefault(stem, []).append(it)
        from .. import autoparts, bases
        out, made = [], []
        seen = lambda d: d in lego_parts.BY_DESIGN or os.path.exists(os.path.join(autoparts.cache_dir(), f"{d}.json"))
        for stem, its in by_stem.items():
            fitted = [d for it in its if seen(d := self._item_design(it))]
            if not fitted:  # never opened: not fitted yet, and listing it is no reason to
                continue
            try:
                fam = self._family(fitted[0])
                if fam and (bases.missing(stem) or self._base_mixed(stem)):  # fitted before bases were made on their own
                    self._ensure_base(fitted[0])
                    made.append(stem)
            except Exception as e:  # noqa: BLE001 - one mould that cannot be fitted hides only itself
                print(f"family of {stem}: {e}")
                continue
            if fam:
                out.append({k: fam[k] for k in ("stem", "face", "title", "designs", "items", "part")}
                           | {"n_prints": len(fam["prints"]), "base": self._base_summary(stem)})
        return {"families": out, "made": made}

    def _draft(self, body) -> tuple[dict, dict]:
        """(family, draft base) for body {design, unused: [texture], speck_px, speck_share, edits,
        remove_patches / keep_patches (patch numbers whose triangles go off / on the base by hand),
        mirror: {on, tol, keep, force} (a symmetric base, bases.mirror_objs), toggle / mirror_toggle:
        points clicked in 3D, whose triangles go on or off the base / the mirror zone}."""
        from .. import bases
        from ..geomdump import joined, load_obj, obj_path
        from ..lego_parts import _closest
        fam = self._family(body["design"])
        if not fam:
            raise ValueError("this part has no shared base: it is in LDraw, or its print is not on the part itself")
        unused = set(body.get("unused") or [])
        prints = [{**p, "used": p["texture"] not in unused} for p in fam["prints"]]
        objs = load_obj(obj_path(fam["stem"]))
        keys = fam["keys"]
        speck = int(body.get("speck_px", bases.SPECK_PX))
        share = float(body.get("speck_share", bases.SPECK_SHARE))
        edits = {k: {"add": list(v.get("add", [])), "remove": list(v.get("remove", []))}
                 for k, v in (body.get("edits") or {}).items()}
        mirror = body.get("mirror") or None
        if mirror:
            mirror = {"on": bool(mirror.get("on")), "tol": float(mirror.get("tol", 0.5)),
                      "force_tol": float(mirror.get("force_tol", 1.0)),
                      "keep": {k: [int(i) for i in v] for k, v in (mirror.get("keep") or {}).items()},
                      "force": {k: [int(i) for i in v] for k, v in (mirror.get("force") or {}).items()}}
        nearest = lambda pt, meshes: min((float(d[0]), k, int(i[0])) for k in keys
                                         for d, i in [_closest(np.asarray([pt], float), meshes[k].tris)])[1:]
        if mirror and body.get("mirror_toggle"):  # clicked: LEGO's triangle there goes in or out of the zone
            _, info = bases.mirror_objs(objs, keys, mirror)
            orig = {k: joined(objs, k) for k in keys}
            for pt in body["mirror_toggle"]:
                k, i = nearest(pt, orig)
                keep, force = mirror["keep"].setdefault(k, []), mirror["force"].setdefault(k, [])
                if i in keep or i in force:  # undoing the user's own earlier click
                    keep[:] = [j for j in keep if j != i]; force[:] = [j for j in force if j != i]
                elif k in info and info[k].zone[i]:
                    keep.append(i)
                else:
                    force.append(i)
        mesh_of = lambda: {k: joined(bases.mirror_objs(objs, keys, mirror)[0], k) for k in keys}
        point = lambda m, i: np.round(m.tris[i].mean(0), 4).tolist()
        draft = bases.compute(objs, keys, prints, speck, edits, mirror, share)
        drop, keep = set(body.get("remove_patches") or []), set(body.get("keep_patches") or [])
        if drop or keep:  # leave out / keep whole patches: their triangles go on the remove / add list
            meshes = mesh_of()
            for k, ids in draft["patch"].items():
                for chosen, put, other in ((drop, "remove", "add"), (keep, "add", "remove")):
                    tris = {i for i, p in enumerate(ids) if p in chosen}
                    if tris:
                        e = edits.setdefault(k, {"add": [], "remove": []})
                        e[other] = [a for a in e[other] if not bases.resolve([a], meshes[k].tris) & tris]
                        have = set().union(*[bases.resolve([a], meshes[k].tris) for a in e[put]]) if e[put] else set()
                        e[put] += [point(meshes[k], i) for i in sorted(tris - have)]
            draft = bases.compute(objs, keys, prints, speck, edits, mirror, share)
        if body.get("toggle"):  # clicked in 3D: the triangle under each point goes on or off the base
            meshes = mesh_of()
            for pt in body["toggle"]:
                k, i = nearest(pt, meshes)
                e = edits.setdefault(k, {"add": [], "remove": []})
                on = draft["patch"][k][i] >= 0
                put, drop_ = ("remove", "add") if on else ("add", "remove")
                undo = [a for a in e[drop_] if i in bases.resolve([a], meshes[k].tris)]
                if undo:  # a click undoing the user's own earlier one
                    e[drop_] = [a for a in e[drop_] if a not in undo]
                else:
                    e[put].append(point(meshes[k], i))
            draft = bases.compute(objs, keys, prints, speck, edits, mirror, share)
        draft["mirror_settings"] = mirror
        if mirror and mirror["on"]:  # triangles forced by hand that found no mirror partner
            _, info = bases.mirror_objs(objs, keys, mirror)
            draft["forced_failed"] = sum(int((~r.zone[[i for i in mirror["force"].get(k, []) if i < len(r.zone)]]).sum())
                                         for k, r in info.items())
        return fam, draft

    # what the base view shows when clicks edit the mirror zone: (title, colour), in the tree's order;
    # what was forced in is a darker shade of the half it joins
    ZONE_GROUPS = {"master": ("Symmetric: the half that is kept", 1), "other": ("Symmetric: its mirror image", 9),
                   "forced": ("Symmetric: forced by you, kept half", 272),
                   "forced_other": ("Symmetric: forced by you, mirror image", 321),
                   "failed": ("Forced, but no mirror partner", 14),
                   "kept": ("Kept as LEGO's (taken out by you)", 4), "off": ("Not symmetric", 16)}

    def _base_view(self, fam: dict, draft: dict, mode: str = "areas") -> dict:
        """A draft base flattened for the 3D view. mode "areas": each patch in its own colour, the
        mirror zone of a symmetric base light blue, the rest plain. "mirror": the mirror zone (its
        kept half and the mirror image apart), the user's forced and kept triangles, the rest plain.
        Its tree lists them."""
        from .. import bases, parts_split
        from ..geomdump import joined, load_obj, obj_path
        from ..lego_parts import _plain
        mirror = draft.get("mirror_settings")
        objs, info = bases.mirror_objs(load_obj(obj_path(fam["stem"])), fam["keys"], mirror)
        entry = lego_parts.AUTO[fam["part"]]
        groups: dict = {}  # (title, colour) -> lines
        zg = self.ZONE_GROUPS
        for k in fam["keys"]:
            tris = joined(objs, k).tris
            ids = draft["patch"][k]
            side = draft["zone"][k]["side"] if k in draft.get("zone", {}) else [0] * len(ids)
            if mode == "mirror" and k in info:
                r = info[k]
                keep, force = set((mirror.get("keep") or {}).get(k, ())), set((mirror.get("force") or {}).get(k, ()))
                src = r.source
                mine = np.isin(src, list(force)) if force else np.zeros(len(src), bool)
                mine |= (r.partner >= 0) & mine[np.maximum(r.partner, 0)]  # and its mirror image
            for i, t in enumerate(tris):
                p = ids[i]
                if mode == "mirror" and k in info:
                    g = (zg["forced"] if side[i] < 0 else zg["forced_other"]) if side[i] and mine[i] \
                        else zg["master"] if side[i] < 0 else zg["other"] if side[i] \
                        else zg["failed"] if src[i] in force else zg["kept"] if src[i] in keep else zg["off"]
                else:
                    g = (f"Area {p + 1}", self.PATCH_COLORS[p % len(self.PATCH_COLORS)]) if p >= 0 else \
                        ("Mirror zone (made symmetric)", 9) if side[i] else ("Plain", 16)
                groups.setdefault(g, []).append(_plain(t))
        also, refs = [], []
        rank = {g: n for n, g in enumerate(zg.values())}
        order = sorted(groups, key=lambda g: (rank.get(g, -1), g[0] != "Plain", not g[0].startswith("Mirror"), g[0]))
        for n, (title, col) in enumerate(order):
            name = f"s\\view{n:02d}.dat"
            text, _ = part_text([], header=PartHeader(title=f"~{title}", name=name), base_lines=groups[(title, col)],
                                cond_lines=False)
            also.append({"name": name, "text": text})
            refs.append(f"1 {col} 0 0 0 1 0 0 0 1 0 0 0 1 {name}")
        text, _ = part_text([], header=PartHeader(title=fam["title"], name=f"{fam['stem']}.dat"),
                            base_lines=refs + [l for l in entry["common"] if l.startswith("5 ")], cond_lines=False)
        view = self._flat_with(text, also, 0)
        view["legend"] = [[t, col, len(groups[(t, col)])] for t, col in order]
        z = draft.get("zone") or {}
        view["caption"] = (f"Shared base {fam['stem']}: {len(draft['patches'])} patterned area"
                           f"{'s' if len(draft['patches']) != 1 else ''}, {draft['share']:.0%} of the part"
                           + (f" · symmetric: {sum(v['share'] for v in z.values()) / max(1, len(z)):.0%} of it"
                              if z else ""))
        return view

    def _draft_view(self, fam: dict, draft: dict) -> dict:
        n = len(self.PATCH_COLORS)
        z = draft.get("zone") or {}
        return {"stem": fam["stem"], "title": fam["title"], "face": fam["face"], "items": fam["items"],
                "share": draft["share"], "speck_px": draft["speck_px"], "speck_share": draft["speck_share"],
                "edits": draft["edits"],
                "mirror": draft.get("mirror_settings"),
                "zone_share": sum(v["share"] for v in z.values()) / len(z) if z else None,
                "forced_failed": draft.get("forced_failed", 0),
                "patches": [{**p, "color": self.PATCH_COLORS[p["number"] % n]} for p in draft["patches"]],
                "prints": [{"texture": p["texture"], "used": p.get("used", True), "item": p.get("item"),
                            "tris": sum(len(v) for v in p["tris"].values()), "outside": p["outside"]}
                           for p in draft["prints"]],
                "base": self._base_summary(fam["stem"])}

    def api_base_draft(self, body):
        """A shared base as the settings would make it ({design, unused, speck_px, edits,
        remove_patches}), not saved: its patches, prints and the clean part in 3D ("view").
        With "frozen": true, the frozen base as it is instead."""
        from .. import bases
        if body.get("frozen"):
            fam = self._family(body["design"])
            b = bases.load(fam["stem"]) if fam else None
            if b:
                body = {"design": body["design"], "unused": [p["texture"] for p in b.get("prints", []) if not p.get("used", True)],
                        "speck_px": b.get("speck_px", bases.SPECK_PX), "speck_share": b.get("speck_share", 0.0),
                        "edits": b.get("edits") or {},
                        "mirror": b.get("mirror")}
        fam, draft = self._draft(body)
        return {**self._draft_view(fam, draft), "view": self._base_view(fam, draft, body.get("view", "areas"))}

    def api_base_why(self, body):
        """Why a patch of a draft base is there (body: the draft's settings and "patch", its number):
        each print that paints it, with how many texture px, and crops of its texture around the
        patch's UV triangles (outlined) as PNG data URLs, ticked prints first. The triangles are
        grouped by where they lie on the texture (an area can span islands far apart); a print
        gets a crop of each group it paints, most px first."""
        from PIL import Image, ImageDraw
        from .. import bases
        from ..geomdump import joined, load_obj, obj_path
        from ..lego_parts import uv_area
        from ..palette import load_image
        fam, draft = self._draft(body)
        number = int(body["patch"])
        patch = next((p for p in draft["patches"] if p["number"] == number), None)
        if not patch:
            raise ValueError(f"the base has no area {number + 1}")
        k = patch["key"]
        uvs = joined(bases.mirror_objs(load_obj(obj_path(fam["stem"])), fam["keys"], draft.get("mirror_settings"))[0], k).uvs
        mine = np.flatnonzero(np.asarray(draft["patch"][k]) == number)
        rgb = self.colors[self.PATCH_COLORS[number % len(self.PATCH_COLORS)]].rgb
        used = {p["texture"]: p.get("used", True) for p in draft["prints"]}
        out = []
        for p in fam["prints"]:
            if p["texture"] not in patch["prints"]:
                continue
            got = bases.painted(p["path"], None, uvs)[mine]
            col, alpha = load_image(p["path"])
            h, w = alpha.shape
            room = uv_area(uvs[mine]) * w * h  # texture px under each triangle
            q = np.stack([uvs[mine][..., 0] * w, (1 - uvs[mine][..., 1]) * h], -1)  # (n, 3, 2) texture px
            crops = []
            for g in _uv_groups(q):
                if not got[g].sum():
                    continue
                lo, hi = q[g].reshape(-1, 2).min(0), q[g].reshape(-1, 2).max(0)
                pad = max(12.0, float((hi - lo).max()) * 0.6)
                x0, y0 = np.maximum(np.floor(lo - pad), 0).astype(int)
                x1, y1 = np.minimum(np.ceil(hi + pad), [w, h]).astype(int)
                zoom = max(1, int(720 // max(x1 - x0, y1 - y0)))  # sharp in the full-screen viewer too
                tex = Image.fromarray(np.dstack([col, alpha]).astype(np.uint8), "RGBA").crop((x0, y0, x1, y1))
                tex = tex.resize((tex.width * zoom, tex.height * zoom), Image.NEAREST)
                cell = max(4, 2 * zoom)  # a checkerboard where the texture is transparent
                yy, xx = np.mgrid[:tex.height, :tex.width]
                board = np.where(((yy // cell + xx // cell) % 2)[..., None] == 0, 205, 160).astype(np.uint8)
                img = Image.fromarray(np.dstack([board, board, board, np.full_like(board, 255)]), "RGBA")
                img.alpha_composite(tex)
                draw = ImageDraw.Draw(img)
                for t in q[g]:
                    draw.polygon([tuple((c - [x0, y0]) * zoom) for c in t], outline=(*rgb, 255), width=max(2, round(zoom / 3)))
                buf = io.BytesIO()
                img.save(buf, "PNG")
                crops.append({"px": int(got[g].sum()), "share": float(got[g].sum() / max(room[g].sum(), 1e-9)), "box": [int(x0), int(y0), int(x1), int(y1)],
                              "img": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
            crops.sort(key=lambda c: -c["px"])
            out.append({"texture": p["texture"], "used": used.get(p["texture"], True), "px": int(got.sum()),
                        "share": float(got.sum() / max(room.sum(), 1e-9)),
                        "main": bool(got.sum() >= bases.SPECK_OF_PRINT * max(p["px"], 1)),
                        "size": [w, h], "crops": crops[:4], "more": max(0, len(crops) - 4)})
        out.sort(key=lambda r: (not r["used"], -r["px"]))
        return {"patch": number, "tris": patch["tris"], "kept": patch["kept"], "speck_px": draft["speck_px"],
                "speck_share": draft["speck_share"], "prints": out}

    def api_base_freeze(self, body):
        """Make (or rebuild) the shared base from the settings, and refit every design of the mould
        so its cells follow the patches. {"job": true}: in the background, like api_autopart."""
        from .. import bases
        if body.get("job"):
            return self._progress_job(lambda: self.api_base_freeze({**body, "job": False}))
        with progress.share(0.0, 0.2, "Working out the shared base"):
            fam, draft = self._draft(body)
        bases.save(fam["stem"], {"keys": draft["keys"], "patch": draft["patch"], "speck_px": draft["speck_px"],
                                 "speck_share": draft["speck_share"],
                                 "edits": draft["edits"], "share": draft["share"], "mirror": draft["mirror"],
                                 "prints": [{"texture": p["texture"], "place": p.get("place"), "used": p.get("used", True)}
                                            for p in draft["prints"]], "auto": bool(body.get("auto")),
                                 "padding": True, "thin": True})  # made without atlas padding, and with thin prints (bases.missing)
        with progress.share(0.2, 1.0), progress.no_cancel():
            self._refit(fam)
        with self._lock:
            self._cache.clear()
        return {**self._draft_view(fam, draft), "parts": [self._part_entry(d) for d in fam["designs"]
                                                          if d in lego_parts.BY_DESIGN]}

    def api_base_delete(self, body):
        """Remove a mould's shared base: its prints are saved as whole parts again."""
        from .. import bases
        fam = self._family(body["design"])
        if fam:
            bases.delete(fam["stem"])
            self._refit(fam)
            with self._lock:
                self._cache.clear()
        return {"ok": True}

    def _refit(self, fam: dict) -> None:
        from .. import autoparts
        designs = [d for d in fam["designs"] if d in lego_parts.BY_DESIGN]
        for i, d in enumerate(designs):
            with progress.share(i / len(designs), (i + 1) / len(designs),
                                f"Refitting the mould's prints to its base ({i + 1} of {len(designs)})"):
                autoparts.unregister(d)
                autoparts.ensure(d, self._faces.get(d, {}))

    @staticmethod
    def _rebrickable(info) -> str:
        """The sticker sheet's Rebrickable part number, "" when the catalogue can't be read."""
        try:
            return builder_app.catalog().elements.get(info.element, {}).get("part", "")
        except Exception:  # noqa: BLE001 - offline: no keyword
            return ""

    def _flat_back(self, body) -> str:
        """Which LDraw sticker back the flat sticker is on, or why none."""
        from PIL import Image
        path = self.image_path(body["image"])
        w, h = Image.open(path).size
        return stickers.surface(stickers.find(path), w, h, bool(body.get("backs", True))).extra.get("back", "")

    def _sticker_extras(self, body, name: str, out_dir: str) -> list[dict]:
        """The formed stickers and shortcuts a sticker's save writes besides it (stickers.extra_parts)."""
        from PIL import Image
        path = self.image_path(body["image"])
        opt = self.options(body.get("options", {}))
        info = stickers.find(path)
        w, h = Image.open(path).size

        last = {}

        def mesh_for(surface):
            surface, pad = prepare_surface(surface, w, h)
            last["pad"] = tuple(pad)
            return self._mesh(path, opt, surface, pad, body.get("vectors"))[1]

        def texmaps(fname, res):
            """A formed sticker's print as textures too, one on each flat stretch of its part:
            ([Texmap] or None, [the picture, when it is not the flat sticker's own])."""
            from ..ldraw_out import cell_texmaps
            if not body.get("texmap"):
                return None, []
            if "flat" not in last:  # the flat sticker's frame: the same picture fits when the formed one's is the same
                last["flat"] = tuple(prepare_surface(
                    stickers.surface(info, w, h, bool(body.get("backs", True))), w, h)[1])
            same = last["pad"] == last["flat"]
            png = os.path.splitext(name if same else fname)[0] + ".png"
            got = cell_texmaps(res.surface.cells, png, (res.work_w, res.work_h))
            return got or None, [] if same or not got else [self._picture(png, path, opt, last["pad"])]
        main = body.get("main_color")
        return stickers.extra_parts(info, mesh_for, (w, h), others=self._stickers, out_dir=out_dir, name=name,
                                    texmaps=texmaps,
                                    formed=bool(body.get("formed", True)),
                                    with_shortcuts=bool(body.get("shortcuts", True)),
                                    backs=bool(body.get("backs", True)),
                                    main_color=int(main) if main not in (None, "") else None,
                                    rebrickable=self._rebrickable(info), header=self._header(body))

    @staticmethod
    def _write_dat(path: str, text: str):
        with open(path, "w", encoding="utf-8", newline="\r\n") as f:
            f.write(text)

    def _built(self, body) -> tuple[str, str, int, list[dict]]:
        """_build, with the texts the page's Text view edited in their place (body.texts: {name: text})."""
        name, text, n, also = self._build(body)
        edited = (body.get("texts") or {}).get(name)
        return name, self._splice(text, edited) if edited else text, n, self._edited(body, also)

    @classmethod
    def _edited(cls, body, extras: list[dict]) -> list[dict]:
        texts = body.get("texts") or {}
        return [{**x, "text": cls._splice(x["text"], texts[x["name"]])} if "text" in x and texts.get(x.get("name"))
                else x for x in extras]

    @staticmethod
    def _splice(generated: str, edited: str) -> str:
        """The edited text's body under the generated header: the header always follows the
        panel's fields (the page copies header edits made in the text into them)."""
        from ..ldraw_out import parse_header
        gl, el = generated.splitlines(), edited.replace("\r\n", "\n").splitlines()
        return "\n".join(gl[:parse_header(gl)[1]] + el[parse_header(el)[1]:]).rstrip("\n") + "\n"

    def api_parttext(self, body):
        """The files a save writes, as text, before anything is written: {name, text, also: [{name, kind, text}]}."""
        name, text, n, also = self._build(body)
        r = {"name": name, "text": text, "faces": n,
             "also": [{k: x[k] for k in ("name", "kind", "text")} for x in also if "text" in x]}
        if body.get("surface") == "sticker":
            out_dir = body.get("out_dir") or self.out_dir
            r["also"] = [{k: x[k] for k in ("name", "kind", "text")}
                         for x in self._sticker_extras(body, name, out_dir) if "text" in x]
        return r

    # -- problem reports (errlog.py) -----------------------------------------
    def api_log(self, body):
        """An error in the page itself ({message, stack, ...}): into the error log."""
        errlog.client_error(body)
        return {"ok": True}

    def api_report(self, body):
        """Write a problem report zip to the Downloads folder and show it there: {path}.
        body: key (the project piece open in the page), images (the textures it shows),
        request (the page's save request for it), note (what the user was doing)."""
        key = body.get("key") or None
        names = list(body.get("images") or [])
        if key and self.project:
            with contextlib.suppress(KeyError):
                names += self.project.item(key)["textures"]
        textures = {}
        for n in dict.fromkeys(names):
            with contextlib.suppress(Exception):
                textures[os.path.basename(n.removeprefix("upload:"))] = self.image_path(n)
        attach = {"request.json": body["request"]} if body.get("request") else {}
        downloads = os.path.join(os.path.expanduser("~"), "Downloads")
        folder = downloads if os.path.isdir(downloads) else os.path.expanduser("~")
        out = os.path.normpath(os.path.join(folder, f"tex2ldraw-report-{time.strftime('%Y%m%d-%H%M%S')}.zip"))
        errlog.report_zip(out, self.project, key, textures, {"note": str(body.get("note") or "")}, attach)
        _reveal(out)
        return {"path": out}

    def api_inbox(self, body):
        """From LDraw Part Studio (File > Make a print in tex2ldraw): {"search": words} for the
        page to search the Library for, and the window comes to the front."""
        search = str(body.get("search") or "").strip()[:200]
        if search:
            with self._lock:
                self.inbox.append({"search": search})
        if self.raise_window:
            try:
                self.raise_window()
            except Exception:  # noqa: BLE001 - the window may be gone
                pass
        return {"ok": True}

    def take_inbox(self) -> dict:
        with self._lock:
            items, self.inbox = self.inbox, []
        return {"items": items}

    @staticmethod
    def api_partstudio_open(body):
        """Open a saved part in LDraw Part Studio: {"result": "sent"} to the running window,
        "started" a new one, or "missing" (the page offers to download it)."""
        from .. import partstudio
        path = os.path.abspath(str(body.get("path") or ""))
        if not os.path.isfile(path):
            raise ValueError(f"No such file: {path} (save the part first)")
        return {"result": partstudio.open_parts([path])}

    @staticmethod
    def api_partstudio_mould(body):
        """Hand a mould's LEGO mesh to LDraw Part Studio, which makes the plain part from it:
        {"result"} as api_partstudio_open's, and {"path"} of the mesh, to open after a download."""
        from .. import handover, partstudio
        path = handover.mould_obj(str(body.get("stem") or ""), str(body.get("name") or ""))
        return {"result": partstudio.open_parts([path]), "path": path}

    def api_partstudio_install(self, body):
        """Download LDraw Part Studio (partstudio.install) and open the part in it. In the
        background: {"job"}, whose result is {"result"} as api_partstudio_open's, or {"failed"}."""
        from .. import partstudio
        path = os.path.abspath(str(body.get("path") or ""))

        def work(job):
            def report(done, total, label):
                job.update(done=done, total=total, label=label, unit="%")
            try:
                partstudio.install(report, lambda: job["cancel"])
            except (ValueError, OSError) as e:
                return {"failed": f"LDraw Part Studio could not be downloaded ({type(e).__name__}: {e})."}
            return {"result": partstudio.open_parts([path]) if os.path.isfile(path) else "installed"}
        return self._start_job(work)

    def api_open_folder(self, body):
        """Show a folder (the .dat folder the Save box names) in the system's file manager, or a
        file (a library's complete.zip, the settings file) selected in its folder."""
        path = os.path.normpath(os.path.abspath(str(body.get("path") or "")))
        if not os.path.exists(path):
            raise ValueError(f"No such folder yet: {path} (it is made on the first Save)")
        _reveal(path)
        return {"path": path}

    def api_header_defaults(self, body):
        """Remember who the parts are by and how they are written: author, ldraw_user, license
        (config.TEXT_KEYS) and digits (config.OPTION_KEYS)."""
        keys = config.TEXT_KEYS + config.OPTION_KEYS
        config.save({k: body.get(k) for k in keys if k in body})
        return {k: config.get(k) for k in keys}

    def _save_dir(self, body) -> str:
        """A project's parts are saved in its parts folder; a single part where the Save box says."""
        if body.get("project_key") and self._project().kind != "singles":
            return self.project.parts_dir
        return body.get("out_dir") or self.out_dir

    def api_save(self, body):
        name, text, n, also = self._built(body)
        key = body.get("project_key")
        out_dir = self._save_dir(body)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, name)
        kept = self._keep_earlier(out) if key and (self.project.item(key).get("export") or {}).get("linked") else None
        self._write_dat(out, text)
        r = {"kept": kept, "path": os.path.abspath(out), "faces": n, "outside": body.get("_outside", 0), "mirror": body.get("_mirror")}
        pics, also = [x for x in also if "data" in x], [x for x in also if "text" in x]
        if also:  # the symmetric half, in the s folder beside the part
            symmetry.write_files(out_dir, [(x["name"], x["text"]) for x in also])
            r["also"] = [{"kind": x["kind"], "name": x["name"]} for x in also]
        if body.get("surface") == "sticker":  # its formed copies and the parts it is stuck on
            extras = self._edited(body, self._sticker_extras(body, name, out_dir))
            for x in extras:
                if "text" in x:
                    self._write_dat(os.path.join(out_dir, x["name"]), x["text"])
            r["also"] = [{k: x.get(k) for k in ("kind", "name", "part", "needs")} for x in extras if "text" in x]
            r["not_made"] = [f"{x['kind']} {x.get('name', '')}: {x['error']}".replace(" :", ":") for x in extras
                             if "error" in x]
            r["backs"] = [f"{name}: {self._flat_back(body)}"] + [f"{x['name']}: {x['back']}" for x in extras
                                                                  if x.get("back")]
            pics += [p for x in extras for p in x.get("pics", [])]  # a formed sticker's own picture
        for x in pics:  # the print's picture (TEXMAP), in the textures folder beside the part
            pic = os.path.join(out_dir, *x["name"].split("/"))
            os.makedirs(os.path.dirname(pic), exist_ok=True)
            with open(pic, "wb") as f:
                f.write(x["data"])
            r["also"] = r.get("also", []) + [{"kind": x["kind"], "name": x["name"]}]
        if key:
            it = self.project.mark_exported(key, out, body.get("settings"))
            r.update(item=self._item_view(it), counts=self.project.counts())
        return r

    @staticmethod
    def _keep_earlier(out: str) -> str | None:
        """A part saved before its settings were kept can't be made again as it was: its file and the
        halves it uses are copied to the "earlier" folder beside it before a new save replaces them."""
        import shutil
        if not os.path.isfile(out):
            return None
        folder, stem = os.path.dirname(out), os.path.splitext(os.path.basename(out))[0]
        copy = os.path.join(folder, "earlier", os.path.basename(out))
        half = re.compile(re.escape(stem) + r"s\d+\.dat$", re.I)
        subs = os.path.join(folder, "s")
        files = [(out, copy)] + [(os.path.join(subs, f), os.path.join(folder, "earlier", "s", f))
                                 for f in (os.listdir(subs) if os.path.isdir(subs) else []) if half.match(f)]
        for a, b in files:
            os.makedirs(os.path.dirname(b), exist_ok=True)
            shutil.copy2(a, b)
        return copy

    @staticmethod
    def _flat_view(text: str, n: int, slot: assembly.Slot | None = None, extra_dirs: tuple[str, ...] = ()) -> dict:
        """The part text flattened as the 3D view takes it, moved into a minifig slot when given.
        tree: its top-level lines as nodes (ldraw_lib.part_tree), and the node of every triangle,
        edge and conditional line, so the view can show, hide and highlight them."""
        flat = flatten_text(text, extra_dirs=extra_dirs)
        nodes, index = part_tree(text, extra_dirs=extra_dirs)
        node = lambda src: [index[s] for s in src.tolist()]
        move = (lambda a: assembly.transform(a, slot)) if slot else (lambda a: a)
        r = lambda a: np.round(move(a), 3).ravel().tolist()
        return {"tris": r(flat.tris), "tri_colors": flat.tri_colors.tolist(),
                "lines": r(flat.lines), "line_colors": flat.line_colors.tolist(),
                "cond": r(flat.cond), "cond_colors": flat.cond_colors.tolist(),
                "winding": flat.tri_winding.tolist(), "source": flat.tri_source.tolist(), "faces": n,
                "quad": flat.tri_quad.tolist(),
                "tree": nodes, "tri_node": node(flat.tri_source), "line_node": node(flat.line_source),
                "cond_node": node(flat.cond_source),
                # where the part's own frame is in the minifig's (the 3D view's outlines go there too)
                "frame": np.round(assembly.matrix4(slot), 6).tolist() if slot else None}

    def _flat_with(self, text: str, also: list[dict], n: int, slot: assembly.Slot | None = None) -> dict:
        """_flat_view of a part flattened with the files it needs besides (a symmetric half) as they would be saved."""
        if not also:
            return self._flat_view(text, n, slot)
        with tempfile.TemporaryDirectory(prefix="tex2ldraw_") as tmp:
            symmetry.write_files(tmp, [(x["name"], x["text"]) for x in also])
            return self._flat_view(text, n, slot, (tmp,))

    def api_preview3d(self, body):
        """The part as it will be saved, flattened through the LDraw library for the 3D view.
        A sticker with on_part is shown as its first shortcut: on its part, with the other
        stickers on it that are saved already."""
        name, text, n, also = self._built(body)
        pics = {x["name"].split("/")[-1]: x["data"] for x in also if "data" in x}
        also = [x for x in also if "text" in x]

        def textured(view, placed=None):
            """view with the print's textures (TEXMAP) for the 3D view. placed: [(a file's text,
            M, t)], each file's blocks moved as the view has the file; this part's own, unmoved,
            without it."""
            from ..ldraw_out import read_texmaps
            maps, urls = [], {}
            for src, M, t in (placed if placed is not None else [(text, None, None)]) if pics else []:
                for m in read_texmaps(src):
                    if m["png"] not in pics:
                        continue
                    if m["png"] not in urls:
                        urls[m["png"]] = "data:image/png;base64," + base64.b64encode(pics[m["png"]]).decode()
                    tris = m["tris"] if M is None else m["tris"] @ M.T + t
                    maps.append({"tris": np.round(tris, 3).ravel().tolist(),
                                 "uvs": np.round(m["uvs"], 5).ravel().tolist(), "image": urls[m["png"]]})
            if maps:
                view["texmap"] = maps
            return view
        if also:
            return {**self._flat_with(text, also, n), "outside": body.get("_outside", 0), "mirror": body.get("_mirror")}
        if body.get("surface") == "sticker" and body.get("on_part"):
            out_dir = body.get("out_dir") or self.out_dir
            extras = self._edited(body, self._sticker_extras({**body, "shortcuts": True}, name, out_dir))
            sc = next((x for x in extras if x["kind"] == "shortcut" and "text" in x), None)
            if sc:
                with tempfile.TemporaryDirectory(prefix="tex2ldraw_") as tmp:
                    self._write_dat(os.path.join(tmp, name), text)
                    for x in extras:
                        if x["kind"] == "formed" and "text" in x:
                            self._write_dat(os.path.join(tmp, x["name"]), x["text"])
                    view = self._flat_view(sc["text"], n, extra_dirs=(tmp, out_dir))
                view["caption"] = f"On {sc['part']}.dat ({sc['name']})" + (
                    f", without {', '.join(sc['needs'])} (not saved yet)" if [x for x in sc["needs"] if x != name] else "")
                # where the shortcut puts this sticker, flat or formed: its textures go there too
                texts = {name.lower(): text, **{x["name"].lower(): x["text"] for x in extras
                                                if x["kind"] == "formed" and "text" in x}}
                for x in extras:
                    pics.update({p["name"].split("/")[-1]: p["data"] for p in x.get("pics", [])})
                placed = []
                for line in sc["text"].splitlines():
                    w = line.split()
                    ref = w[14].replace("/", "\\").split("\\")[-1].lower() if len(w) == 15 and w[0] == "1" else ""
                    if ref in texts:
                        v = np.array(w[2:14], float)
                        placed.append((texts[ref], v[3:].reshape(3, 3), v[:3]))
                return textured(view, placed)
            why = next((x["error"] for x in extras if x["kind"] == "shortcut" and "error" in x), "no part to show it on")
            view = self._flat_view(text, n)
            view["caption"] = f"Not on its part: {why}"
            return textured(view)
        return textured(self._flat_view(text, n))

    def api_assembly3d(self, body):
        """Minifig parts in their slots ({parts: [{slot, request?}]}): each built like
        api_preview3d, or the plain LDraw part without a request. A part that fails
        comes back with its error, so the others still show."""
        out = []
        for p in body.get("parts") or []:
            slot = assembly.BY_ID[p["slot"]]
            try:
                if p.get("request"):
                    _, text, n, also = self._built(p["request"])
                    also = [x for x in also if "text" in x]
                else:
                    text, n, also = f"0 BFC CERTIFY CCW\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 {slot.part}.dat\n", 0, []
                out.append({"slot": slot.id, **self._flat_with(text, also, n, slot)})
            except Exception as e:
                errlog.error(e, "assembly", slot.id, p.get("request"))
                out.append({"slot": slot.id, "error": errlog.message(e)})
        return {"parts": out}

    def api_original3d(self, body):
        """The original model of the texture's part (original geom OBJ) with the decoration
        textures on its UVs, moved into the LDraw part's frame so it lines up with
        the 3D preview. {"available": False} when there is no OBJ for the design."""
        from .. import autoparts, geomdump
        name = os.path.basename(body.get("image") or "")
        m = NAME_RE.match(name)
        design = body.get("design") if str(body.get("design") or "").startswith("custom-") else (
            revisions.design_for(name)[0] if m else None)
        if not design:
            return {"available": False, "reason": "No design ID in the file name"}
        custom = design.startswith("custom-")
        spec = lego_parts.BY_DESIGN.get(design)
        stem = spec.dump if spec and spec.dump else autoparts.obj_stem(design) or lego_parts.design_number(design)
        root = autoparts.custom_root() if custom else config.geomdump_dir()
        if not geomdump.obj_path(stem, root):
            return {"available": False, "reason": f"No original geom OBJ for design {stem}"}
        part = (TILES[design][0] if design in TILES else CURVED_PARTS[design][0] if design in CURVED_PARTS
                else spec.part if spec else None)
        objs, label, aligned, pose = None, f"Original model ({stem}.obj)", False, {}
        own = part is not None and autoparts.is_original(part)  # the part is this geometry, in its frame
        if own:
            objs, label = geomdump.load_obj(geomdump.obj_path(stem, root)), label + ", the part is built from it"
        elif part:
            try:
                pose = {"tilt_x": spec.tilt_x, "mirror_x": spec.mirror_x, "turn": tuple(spec.turn)} if spec else {}
                plain_name = lego_parts.real_part(part)
                objs, res = geomdump.part_mesh(stem, plain_name + ".dat", root, **pose)
                label += f", fitted to {plain_name}.dat ({res:.2f} LDU)"
                aligned = True
            except Exception as e:  # no LDraw library or part: show it unaligned
                label += f", not aligned ({type(e).__name__})"
        if objs is None:
            objs = geomdump.load_obj(geomdump.obj_path(stem, root))
            pts = np.concatenate([o.tris.reshape(-1, 3) for o in objs.values()])
            mid = (pts.min(0) + pts.max(0)) / 2
            objs = {k: o.moved(o.tris - mid) for k, o in objs.items()}
        # every printed face of this decoration, on the OBJ object named like it (or the
        # part spec's objects for that face, e.g. arm prints on Exp_ColorChange_1+Shell)
        faces, second = {}, set()  # second: objects whose print is on their second UV set ("@uv1")
        if custom:  # the user's images, one per face of the custom part
            for face, obj in (spec.faces if spec else ()):
                img = (body.get("sides") or {}).get(face)
                if img:
                    for k in obj.split("+"):
                        faces.setdefault(geomdump.object_name(k).lower(), img)
                        second |= {geomdump.object_name(k).lower()} if k.endswith(geomdump.UV1) else set()
        else:
            deco, idx = m.group(1), m.group(2)
            for f in self._files if name in self._files else [name]:
                fm = NAME_RE.match(f)
                if fm and fm.group(1) == deco and fm.group(2) == idx and fm.group(3) == m.group(3):
                    faces[f[len(f"{deco}_{idx}_"):-4].lower()] = f
                    for face, obj in (spec.faces if spec else ()):
                        if face.lower() == fm.group(4).lower():
                            for k in obj.split("+"):
                                faces.setdefault(geomdump.object_name(k).lower(), f)
                                second |= {geomdump.object_name(k).lower()} if k.endswith(geomdump.UV1) else set()
        # in a minifig slot ({slot}) only when it is in the LDraw part's frame; unaligned it would land anywhere
        slot = assembly.BY_ID.get(body.get("slot") or "")
        placed = bool(slot) and (aligned or own)
        move = (lambda a: assembly.transform(a, slot)) if placed else (lambda a: a)
        # a multi-colour mould's regions in their own colours, as the LDraw part has them (the rest: the part colour)
        regions = {}
        if not custom and name in self._dirs:
            try:
                regions = autoparts.region_colors(os.path.join(self._dirs[name], name))
            except Exception:  # noqa: BLE001 - no set model or LDConfig: one colour, as before
                regions = {}
        out = []
        for k, o in objs.items():
            tex = faces.get(k.lower())
            if k.startswith("VME_") and not tex:
                continue  # other decorations' surfaces (and other moulds' variants): the shell covers them
            uvs = o.uvs1 if k.lower() in second and o.uvs1 is not None else o.uvs
            out.append({"name": k, "tris": np.round(move(o.tris), 3).ravel().tolist(),
                        "uvs": np.round(uvs, 5).ravel().tolist(), "texture": tex,
                        **({"color": regions[k]} if k in regions else {})})
        if aligned:
            studs = _missing_studs(stem, plain_name, root, tuple(sorted(pose.items())))
            if len(studs):
                out.append({"name": "Studs (from LDraw)", "tris": np.round(move(studs), 3).ravel().tolist(),
                            "uvs": [0.0] * (len(studs) * 6), "texture": None})
                label += f", {plain_name}.dat studs added"
        return {"available": True, "label": label, "objects": out, "placed": placed}


@lru_cache(maxsize=None)
def _base_category(part: str | None) -> str:
    """The !CATEGORY line of an LDraw part, "" when it has none (LDraw then takes the title's first word)."""
    from ..ldraw_lib import find_file, read_text
    p = find_file(part + ".dat") if part else None
    if not p:
        return ""
    for line in read_text(p).splitlines():
        t = line.split(None, 2)
        if t[:2] == ["0", "!CATEGORY"] and len(t) > 2:
            return t[2].strip()
        if t and t[0] != "0":
            break
    return ""


@lru_cache(maxsize=64)
def _missing_studs(stem: str, part: str, root: str, pose: tuple) -> np.ndarray:
    """The LDraw part's studs that the original geom lacks, as (n, 3, 3) triangles.

    The original shells have no studs: LEGO's app adds them at run time from
    the connectivity grids in its primitive files, which are keyed by an asset
    ID the dump does not link to the design. The fitted LDraw part has them in
    the same frame, so each stud primitive is taken from there unless the
    original surface already runs through it (a head's neck, a tube it models).
    """
    from .. import geomdump
    from ..ldraw_lib import stud_instances
    objs, _ = geomdump.part_mesh(stem, part + ".dat", root, **dict(pose))
    shell = geomdump.FaceMesh(np.concatenate([o.tris for o in objs.values()]), None)
    keep = []
    for tris in stud_instances(part + ".dat"):
        pts = tris.reshape(-1, 3)[:: max(1, len(tris) * 3 // 60)]
        d = np.linalg.norm(geomdump._closest_points(pts, shell) - pts, axis=1)
        if np.median(d) > 0.5:  # LDU
            keep.append(tris)
    return np.concatenate(keep) if keep else np.zeros((0, 3, 3))


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, payload, ctype="application/json"):
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _file(self, path, ctype):
            with open(path, "rb") as f:
                self._send(200, f.read(), ctype)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            t0 = time.perf_counter()
            try:
                if u.path in ("/", "/index.html"):  # with what the page remembers, so it opens as it was left
                    with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as f:
                        page = f.read().replace("/*PREFS*/{}/*END*/", json.dumps(app.prefs()).replace("</", "<\\/"), 1)
                    page = page.replace("{{VERSION}}", __version__)
                    # --review: the first page of this run opens in Review, whatever mode was left last
                    start, app.start_mode = app.start_mode, ""
                    page = page.replace('/*START*/""/*END*/', json.dumps(start), 1)
                    search, app.start_search = app.start_search, ""
                    page = page.replace('/*SEARCH*/""/*END*/', json.dumps(search).replace("</", "<\\/"), 1)
                    return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
                if u.path in ("/icon.svg", "/icon.png", "/favicon.ico"):  # the app's logo
                    name = "icon.ico" if u.path == "/favicon.ico" else u.path[1:]
                    kind = {"svg": "image/svg+xml", "png": "image/png", "ico": "image/x-icon"}[name[-3:]]
                    return self._file(os.path.join(STATIC, name), kind)
                if u.path == "/three.min.js":
                    return self._file(os.path.join(STATIC, "three.min.js"), "text/javascript")
                if u.path.startswith("/img/"):
                    return self._file(app.image_path(unquote(u.path[5:])), "image/png")
                if u.path == "/api/inbox":  # the page's poll for LDraw Part Studio's requests: not logged
                    return self._send(200, app.take_inbox())
                if u.path == "/api/builder/img":  # set / element pictures, cached on disk
                    kind = "set" if "set" in q else "element"
                    img = builder_app.image(kind, q.get(kind, [""])[0])
                    return self._send(200, img[0], img[1]) if img else self._send(404, {"error": "no picture"})
                if u.path == "/api/review/tex":  # a print's texture, from the Library or the review cache
                    from .. import review
                    path = review.texture_path(q.get("f", [""])[0])
                    return self._file(path, "image/png") if path else self._send(404, {"error": "no texture"})
                if u.path == "/api/review/thumb":  # the Parts Tracker's small picture of a part
                    from .. import review
                    tp = review.tracker_parts().get(q.get("name", [""])[0].lower())
                    img = review.thumbnail(tp) if tp else None
                    if not img:
                        return self._send(404, {"error": "no picture"})
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(img)))
                    self.send_header("Cache-Control", "max-age=86400")
                    self.end_headers()
                    self.wfile.write(img)
                    return
                if u.path == "/api/review/img":  # a picture Rebrickable's API named
                    from .. import review
                    img = review.remote_image(q.get("u", [""])[0])
                    return self._send(200, img[0], img[1]) if img else self._send(404, {"error": "no picture"})
                if u.path == "/api/ldd/img":  # a print, straight from LDD's database
                    return self._file(ldd.decoration_png(q.get("deco", [""])[0]), "image/png")
                route = {"/api/colors": app.api_colors, "/api/fonts": app.api_fonts, "/api/parts": app.api_parts, "/api/siblings": app.api_siblings,
                         "/api/textures": app.api_textures, "/api/groups": app.api_groups,
                         "/api/settings": app.api_settings, "/api/update": app.api_update, "/api/project": app.api_project,
                         "/api/home": app.api_home,
                         "/api/builder/sets": app.api_builder_sets, "/api/builder/parts": app.api_builder_parts,
                         "/api/builder/booklets": app.api_builder_booklets,
                         "/api/builder/job": app.api_builder_job, "/api/builder/partsearch": app.api_builder_partsearch,
                         "/api/builder/part": app.api_builder_part, "/api/ldraw/search": app.api_ldraw_search,
                         "/api/ldd/designs": app.api_ldd_designs, "/api/ldd/decos": app.api_ldd_decos,
                         "/api/original/search": app.api_original_search, "/api/original/revisions": app.api_revisions, "/api/photo/parts": app.api_photo_parts, "/api/rebrickable": app.api_rebrickable,
                         "/api/families": app.api_families, "/api/plain/parts": app.api_plain_parts,
                         "/api/review/parts": app.api_review_parts, "/api/review/facts": app.api_review_facts}.get(u.path)
                if route:
                    self._send(200, route(q))
                    return errlog.record("GET", u.path, 200, (time.perf_counter() - t0) * 1000, q)
                self._send(404, {"error": "not found"})
            except FileNotFoundError as e:
                errlog.record("GET", u.path, 404, (time.perf_counter() - t0) * 1000, q, str(e))
                self._send(404, {"error": str(e)})
            except Exception as e:  # e.g. the Builder app API is unreachable
                traceback.print_exc()
                errlog.record("GET", u.path, 500, (time.perf_counter() - t0) * 1000, q, errlog.message(e))
                errlog.error(e, "GET", self.path)
                self._send(500, {"error": errlog.message(e)})

        def do_POST(self):
            u = urlparse(self.path)
            route = {"/api/convert": app.api_convert, "/api/save": app.api_save,
                     "/api/parttext": app.api_parttext, "/api/header/defaults": app.api_header_defaults,
                     "/api/open-folder": app.api_open_folder, "/api/inbox": app.api_inbox,
                     "/api/partstudio/open": app.api_partstudio_open,
                     "/api/partstudio/mould": app.api_partstudio_mould,
                     "/api/partstudio/install": app.api_partstudio_install,
                     "/api/builder/open": app.api_builder_open,
                     "/api/nearest": app.api_nearest,
                     "/api/photo/straighten": app.api_photo_straighten, "/api/photo/fit": app.api_photo_fit, "/api/photo/head": app.api_photo_head, "/api/photo/page": app.api_photo_page, "/api/photo/unroll": app.api_photo_unroll, "/api/photo/show": app.api_photo_show, "/api/photo/part": app.api_photo_part, "/api/photo/link": app.api_photo_link, "/api/photo/picture": app.api_photo_picture, "/api/photo/copy": app.api_photo_copy, "/api/photo/key": app.api_photo_key, "/api/photo/key-page": app.api_photo_key_page, "/api/photo/ai": app.api_photo_ai, "/api/photo/colours": app.api_photo_colours,
                     "/api/upload": app.api_upload, "/api/preview3d": app.api_preview3d,
                     "/api/assembly3d": app.api_assembly3d, "/api/project/assembly": app.api_project_assembly,
                     "/api/original3d": app.api_original3d, "/api/autopart": app.api_autopart,
                     "/api/autopart/override": app.api_autopart_override,
                     "/api/custom/inspect": app.api_custom_inspect, "/api/custom/add": app.api_custom_add, "/api/custom/refit": app.api_custom_refit,
                     "/api/settings": app.api_save_settings, "/api/update/open": app.api_update_open, "/api/update/install": app.api_update_install, "/api/update/auto": app.api_update_auto, "/api/pick-folder": app.api_pick_folder,
                     "/api/unofficial/update": app.api_unofficial_update,
                     "/api/prefs": app.api_prefs,
                     "/api/builder/fetch": app.api_builder_fetch, "/api/builder/cancel": app.api_builder_cancel,
                     "/api/builder/refresh": app.api_builder_refresh, "/api/builder/index": app.api_builder_index,
                     "/api/ldd/import": app.api_ldd_import,
                     "/api/project/open": app.api_project_open, "/api/project/close": app.api_project_close,
                     "/api/project/item": app.api_project_item, "/api/project/add": app.api_project_add,
                     "/api/project/remove": app.api_project_remove, "/api/project/refetch": app.api_project_refetch,
                     "/api/project/restore": app.api_project_restore, "/api/home/singles": app.api_home_singles,
                     "/api/home/set": app.api_home_set, "/api/home/unlist": app.api_home_unlist,
                     "/api/home/relist": app.api_home_relist, "/api/home/earlier": app.api_home_earlier, "/api/home/new": app.api_home_new,
                     "/api/builder/ldraw": app.api_builder_ldraw, "/api/builder/model": app.api_builder_model,
                     "/api/rebrickable/key": app.api_rebrickable_key,
                     "/api/rebrickable/disconnect": app.api_rebrickable_disconnect,
                     "/api/rebrickable/open": app.api_rebrickable_open,
                     "/api/base/draft": app.api_base_draft, "/api/base/freeze": app.api_base_freeze,
                     "/api/base/delete": app.api_base_delete, "/api/base/why": app.api_base_why, "/api/mirrorpx": app.api_mirrorpx, "/api/unrollcarry": app.api_unrollcarry, "/api/patternable/write": app.api_patternable_write, "/api/followmesh": app.api_followmesh, "/api/meshlines": app.api_meshlines, "/api/printsides": app.api_printsides,
                     "/api/plain/build": app.api_plain_build, "/api/plain/save": app.api_plain_save,
                     "/api/review/open": app.api_review_open, "/api/review/check": app.api_review_check,
                     "/api/review/diff": app.api_review_diff, "/api/review/rectify": app.api_review_rectify, "/api/review/original": app.api_review_original,
                     "/api/review/page": app.api_review_page, "/api/review/surface": app.api_review_surface, "/api/review/turn": app.api_review_turn,
                     "/api/report": app.api_report, "/api/log": app.api_log}.get(u.path)
            if not route:
                return self._send(404, {"error": "not found"})
            t0, body = time.perf_counter(), None
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                self._send(200, route(body))
                if u.path != "/api/log":  # the page's own error reports are logged, not a step of its history
                    errlog.record("POST", u.path, 200, (time.perf_counter() - t0) * 1000, body)
            except Exception as e:
                traceback.print_exc()
                errlog.record("POST", u.path, 500, (time.perf_counter() - t0) * 1000, body, errlog.message(e))
                errlog.error(e, "POST", u.path, body)
                self._send(500, {"error": errlog.message(e)})
    return H


def _reveal(path: str) -> None:
    """Show a file in the system's file manager, selected where it can be; quietly nothing elsewhere."""
    import subprocess
    import sys
    try:
        if sys.platform == "win32" and os.path.isdir(path):
            subprocess.Popen(["explorer", os.path.normpath(path)])
        elif sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path] if os.path.isdir(path) else ["open", "-R", path])
        else:
            subprocess.Popen(["xdg-open", path if os.path.isdir(path) else os.path.dirname(path)])
    except OSError:
        pass


def _mould_of(design: str) -> str:
    """The mould number Rebrickable knows a texture design by: 11003626 -> 3626 (others as they are).
    Many moulds have another number than their textures (11208696 -> 42861): the part index says."""
    design = lego_parts.without_rev(str(design or ""))
    if not (len(design) == 8 and design.startswith("11") and design.isdigit()):
        return design
    number, printed = str(int(design[2:])), builder_app.design_moulds().get(design, [])
    return number if number in printed or not printed else printed[0]


def _rb_print(design: str, deco: str) -> str:
    """The Rebrickable printed part a texture's decoration is, "" when Rebrickable files none under it:
    through the Builder app element carrying the print (1000035 -> element 6192037 -> 3626cpr...),
    else the decoration as a LEGO design id, as LDD's are (49610 -> 3070bpr0199)."""
    deco, mould = str(deco or ""), _mould_of(design)
    if not deco.isdigit() or not mould:
        return ""
    els = builder_app.catalog().elements
    printed = builder_app.design_moulds().get(lego_parts.without_rev(str(design)), [])
    for number in dict.fromkeys([mould, *printed]):  # a texture may be on several moulds
        for ie in builder_app.mould_elements(number):
            if ie.el.decoration == deco and (part := (els.get(ie.el.element) or {}).get("part")):
                return part
    return ldd.print_part(deco, {mould}).get("part", "")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tex2ldraw.ui")
    ap.add_argument("--textures", help="no longer used: prints are the ones the app fetched")
    ap.add_argument("--ldraw", help="LDraw library folder or complete.zip (saved to the settings)")
    ap.add_argument("--unofficial", help="unofficial LDraw parts: a folder or ldrawunf.zip (saved to the settings)")
    ap.add_argument("--out", help="output folder (saved to the settings)")
    ap.add_argument("--ldconfig", help="LDConfig.ldr to use instead of the library's")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="do not open the page in a browser")
    ap.add_argument("--window", action="store_true", help="open the page in its own app window (or a small control window plus the browser)")
    ap.add_argument("--search", help="search the Library for this when the page opens (LDraw Part Studio's Make a print)")
    ap.add_argument("--review", action="store_true", help="open in Review: patterned parts on the Parts Tracker checked against LEGO's own")
    a = ap.parse_args(argv)
    given = {"ldraw_dir": a.ldraw, "unofficial_dir": a.unofficial, "out_dir": a.out}
    if any(given.values()):
        config.save({k: v for k, v in given.items() if v})
    errlog.logger()  # the error log notes each start, with the version
    from .. import updates
    updates.cleanup()  # the version an update moved aside, if this start follows one
    app = App(a.ldconfig)
    app.start_mode = "review" if a.review else ""
    app.start_search = a.search or ""
    srv = None
    # the next free port when this one is taken, else any (Windows can reserve whole ranges)
    for port in [*range(a.port, a.port + 20), 0]:
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit("no free port")
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    from .. import partstudio  # where LDraw Part Studio finds this tex2ldraw
    import atexit
    atexit.register(partstudio.withdraw, partstudio.announce(srv.server_address[1]))
    print(f"Tex2LDraw UI on {url}  ({len(app._files)} textures; settings in {config.config_path()})", flush=True)
    if a.window:
        from . import window
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        shown = window.run(url, app)
        srv.shutdown()
        if shown:
            return
        # no GUI at all: serve on this thread and use the browser
    if not a.no_browser:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
