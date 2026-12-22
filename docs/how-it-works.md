# How tex2ldraw works

Notes on the code for those who change it. See the [README](../README.md) for how to use it.

Texture names are LEGO's: `<decoration>_<index>_VME_1100<design>_<kind>_<face>_<n>.png`, e.g.
`1000023_0_VME_11003626_2DP_Front_1.png`. Design 3626 is the head (LDraw 3626c), 3814 the torso (973), 3069 the 1 x 2
tile (3069b). A mould's OBJ is named by its design number (`GeomDump/OBJ/<design>.obj`); it has the object `Shell`
(the plain part) and one per printed face, named like the end of the texture's name (`VME_11003626_2DP_Front_1`), with
UVs. Units are metres, Y up, front +Z (LDraw is x2500 with Y and Z flipped, and an offset per part found by ICP in
`geomdump.part_mesh`).

## Pipeline (tex2ldraw/)

1. `palette.py` — load RGBA, fill transparent RGB from nearest opaque pixel,
   resize to ~800 px working size (cubic upscale gives sub-pixel edges),
   k-means in Lab, drop anti-aliasing blend clusters, snap clusters to LDraw
   colours (`colors.py` loads LDConfig; print colours = solid + metallic/pearl,
   no Modulex/Fabuland/etc). A colour also matches a code at its "LEGO ink"
   (`data/lego_inks.json`, `colors.lego_inks`): how LEGO's textures render that
   ink, e.g. black as #323232, which LDConfig distance alone snaps to 316.
   Refit with `bench/fit_inks.py` from a `bench/paired.py` run.
   Keeps clusters so the UI can remap them.
   Transparent = colour 16.
2. `regions.py` — remove diagonal pinches, merge specks and thin blend slivers
   (tested in sRGB), 4-connected regions.
3. `boundary.py` — trace region boundaries once as chains on the pixel-corner
   lattice between junctions (shared by both neighbours ⇒ crack-free).
4. `simplify.py` / `mesh.py` — corner detection, staircase smoothing,
   Douglas-Peucker; assemble region polygons, re-simplify less where invalid;
   constrained Delaunay (shapely) per region, merge triangle pairs into convex
   quads. With a surface, regions are first cut along the surface's cells
   (neighbouring cells on one plane whose maps agree are merged first,
   `surfaces.merge_flat`, so a flat face cuts nothing).
5. `surfaces.py` — where faces land. A `Surface` is a list of flat `Cell`s
   (texture-px polygon + affine px→LDraw). Tiles use `ldraw_out.FacePlacement`
   instead. Torso: one cell (8-sided front outline at z=∓10). Head: 16-segment
   half cylinder (y 4..17) + t04o6250 rims (y 0..4, 17..21), 8×9 facets;
   non-affine rim facets are split into two triangles.
6. `ldraw_out.py` — `face_lines`, `part_text`, `write_part`, `write_dat`.
   Base lines per part in `surfaces.base_lines` (e.g. `s\3626cs01.dat` for a
   front-only head, `s\3626cs02.dat` for front+back, `s\973s01.dat` + neck +
   plain quads for torsos).
7. `score.py` — render faces back to pixels, ΔE vs source, mesh check (every
   interior edge used exactly twice, open edges only on the domain border).

`pipeline.py` ties it together: `quantize_image` (cacheable) → `build_mesh`
(cheap, takes colour remaps), `prepare_surface` pads the texture when a
surface reaches past its edges.

## Projections (surfaces.surface_for)

- `lego` (default): stored constants `LEGO_HEAD` (arc model: px = 256 +
  12.42·13·angle, py = 59.47 + 18.65·y) and `LEGO_TORSO` (affine per side),
  fitted from GeomDump 3626/3814 UVs. Same for all textures of those designs
  (2DP and LEG variants verified identical). `bench/fit_lego_projection.py`
  refits; a test checks the constants still match.
- `classic`: earlier calibrated guesses (planar head projection fitted to the
  official 3626cp patterns; torso bounding-box mapping). Loses prints on head
  sides — that was the reason for `lego`.
- `geomdump`: refit live from the OBJ.

## LEGO's Builder app (lego.py)

`lego.py` is the only way to it: what can be asked, as plain functions. The answers come from `lego-bridge`, a program of
its own that is not in this repo; without it `lego.available()` is False and questions raise `lego.Unavailable`.
`lego_program.py` starts it and keeps it running (JSON lines on stdin and stdout, several requests at once, with progress
and cancelling), `lego_wire.py` is the format (bump `PROTOCOL` when it changes) and `lego_model.py` the data.
`builder_app.py` is the rest: folders, writing OBJs, names, the part search.

## The LDraw library: folders and zips (`library.py`)

Every read of the library goes through `library.py`: `find` (what `ldraw_lib.find_file`
returns), `read_text`, `first_line`, `listdir`, `ok`, `stamp`. The official library
(`ldraw_dir`) and the unofficial parts (`unofficial_dir`, else the library's `unofficial`
folder, else `ldrawunf.zip` beside it) are each a folder or a zip; `complete.zip` keeps its
files under `ldraw/`, `ldrawunf.zip` at its top (`zip_base` finds either). A file in a zip
has a path as if the zip were a folder (`.../complete.zip/ldraw/parts/3001.dat`), so
`os.path.dirname` tricks (is it a primitive?) keep working; never `open()` such a path,
use `read_text`. Zip lookups ignore case. Sources are cached and a replaced zip is
noticed within `RECHECK` seconds; `config.save` resets them. `prims.available` lists only
official primitives, since a written pattern must not depend on unofficial files.

UI (`ui/server.py` + `ui/static/index.html`, stdlib HTTP server): texture
browser, per-cluster colour remap with LDraw colour picker, detail sliders,
Front/Back sides for torso/head (partner texture found automatically, each
side keeps its own remap), projection picker, 2D views and a three.js (r128,
vendored in ui/static) 3D tab that flattens the exact part to be saved via `ldraw_lib.py`.

## Benchmarks (bench/)

- `official.py`: 169 official 3069bp tiles rasterised and re-vectorised:
  median 98.5 % pixel agreement, ~1.2× official face count.
- `curved.py`: round trip on official 973p / 3626cp fronts: ~99 % surface
  agreement (classic projection; the round trip is projection-consistent).
- `paired.py`: LEGO's own textures against the official LDraw pattern of the same
  print (Builder app element → Rebrickable print → `rebrickable_ldraw.json`), compared
  in 3D on both flattened parts; assemblies (76382, 73200b) are placed like the
  official's moulds, and quarter turns about Y are tried. Writes `pairs.csv`,
  `confusion.json` (official code → ours) and `pairs.jsonl` (input to
  `fit_inks.py`) to `out/paired`. 2026-10-22, 861 pairs, medians over the 774 that
  share a surface: shape agreement ~82 %; colour agreement 17.6 % → 52.6 % with
  the LEGO inks (black had snapped to 316). Left: 0 → 83 (Pearl Black), 80 → 315
  (no single ink for Metallic Silver helps), thin black outlines lost (0 → 16),
  and 87 pairs whose fitted part doesn't lie on LDraw's (e.g. Mario tiles 11211744
  built as 69808 instead of cut into 3068b).
- `fit_inks.py`: fits `data/lego_inks.json` from `pairs.jsonl`; `--check` scores
  inks fitted on half the elements on the other half (45.6 % → 73.2 % of print
  area snapping to the official's code).
- `uv_check.py`, `head_fit.py`, `surface_fit.py`, `color_match.py`: mapping
  calibration / diagnostics used along the way.

## Parts LDraw lacks (`parts_split.py`)

An autoconverted part (built from its original geometry, `autoparts.fit_original`) whose
print lies over its plain objects is saved the way the library builds 69060/51538p01: a
clean `<mould>.dat` of subfiles, each colour region (Shell, Exp_ColorChange_N) split into
"without Patternable Surfaces" and its patternable surfaces (UV islands any known print of
the mould paints on); the patterned part references the same subfiles but swaps each
region's patternable one for `s\<pattern>sNN.dat` (same NN). Colour changes are on the
reference lines (`1 19 ... s\...`), from the set model's `materials` (one LEGO colour per
object, `builder_app.texture_materials`) through LDConfig's `// LEGOID` comments
(`colors.lego_colors`). Cells of such a fit carry their object in `parent` and never merge
across objects. One side per part and no symmetry so far; other parts are saved as before.
The UI marks these parts "Autoconverted · not in LDraw" (badge over the views, the part list).

Shared bases (`bases.py`, v0.15.0): a family is every print of one original-geometry mould
(OBJ stem) with a whole-part print on its plain objects. `bases.compute` marks the triangles
any print paints (alpha >= 128 after `place_pattern` with the print's stored placement,
grown 1 px), drops patches no print paints more than `speck_px` texture px of, fills plain
holes, applies the user's add/remove triangle edits, and numbers the patches largest first.
Frozen bases live in `<settings>/autoparts/bases/<stem>.json`; their `stamp` is in the
autoparts cache key and `fit_original` merges cells per (region, patch), each cell with its
`patch` (`Cell.patch`, carried through every Cell copy). `parts_split` then writes
`s01` without the patches plus one subfile per patch, and `_split_part` puts a print's
faces in a pattern subfile only for the patches it paints (faces off the base are dropped
and counted, `outside` in save/preview). UI: `/api/families`, `/api/base/draft|freeze|delete`;
the banner over the project list, the Shared base panel, the base mode of the 3D view
(`FAM` in index.html) and Save all (each item's `requestFrom(itemSettings)` to /api/save).
Clicks in the base view toggle a triangle (`toggle`); patch edits are stored as points
(triangle centroids, `bases.resolve`) so they survive the mesh being rebuilt.
A mould LDraw lacks always has a base: the first print of it opened in any project
(`api_autopart` → `_ensure_base`) freezes one with the defaults from every print the texture
folders hold (`"auto": true` in its JSON), and `/api/families` makes one for moulds fitted before
that (it answers `made`, and the page refetches those parts). One print in a project is enough for
a family; designs never fitted are left out of the list rather than fitted for it.

Symmetric bases (`mirror.py`, v0.16.0): LEGO's animal meshes are only nearly symmetric (69901:
65% of vertices have an exact mirror, the rest up to ~0.5 LDU off, and quads are split along
other diagonals), and their UV atlases are not mirrored, so texture symmetry (symmetry.py)
can't apply. `mirror.symmetrize` pairs vertices (mutual nearest mirror within `tol`, open
borders fixed), snaps the other side onto the master side's mirror image, takes as the zone
the groups of triangles linked by overlapping each other's mirror images whose corners all
pair (a flipped quad is one group of four; then groups at a border edge whose mirror isn't
one are dropped), and rebuilds the zone as its master half (cut at the plane) plus that half
mirrored, each mirrored triangle mapped by the UVs of LEGO's triangle under it. Watertight
(T-junctions only where a zone border crosses the plane). `bases.mirror_objs` applies it per
print object; a base's `mirror` settings ({on, tol, plane, keep, force}: original triangle
numbers) are in the stamp; patches are made mirror-closed in the zone and `patch_mirrors`
pairs them. `fit_original` builds from the rebuilt mesh, cells grouped by (region, patch,
side) so none crosses the plane. `_split_part` → `_mirror_groups`: per self-symmetric patch or
pair, `parts_split.mirror_score` (samples each face, mirrors it in 3D, finds the face of the
same colour there through the cells' affine maps) ≥ 0.97, or the print's `mirror_areas`
override, writes a half drawn twice / one patch drawn mirrored (`build(mirrors=, plane=)`).
69901 at 0.5 LDU: 95% symmetric; 1029397's face 98% alike → half. The texture "Symmetric"
option is ignored on a shared base (rebuilt without it). Not yet: multi-face moulds; the
clean part's plain subfiles are not written as halves.
Forced triangles (`force`): their corners pair with the vertex nearest their mirror image within
`force_tol` (settings key, default 1 LDU) both ways, and the triangles their mirror image overlaps are
forced too until none is new, so one click next to the zone makes it symmetric with it (forcing
only loosened the clicked side before, so it needed both sides clicked). In the editor, `FAM.click`
picks what clicks change (bar over the 3D view, `#baseBar`) and the draft's view follows it
(`view: "mirror"` → `ZONE_GROUPS` in server.py: kept half, mirror image, forced, forced but
unpaired, kept as LEGO's); the triangle under the mouse is tinted with what a click does.

Vector editor: `VE.lines` is the selection: click, Ctrl/Cmd-click (also on a point; a Mac's
Ctrl-click arrives as button 2), left-drag box (lines wholly inside); right/middle-drag pans.
Mirror ⇢/⇠ (`mirrorSelected`) mirrors in the texture across the selection's middle. Mirror on
part (`mirrorOnPart`, `/api/mirrorpx` → `mirror.map_px`) maps texture px through the mesh:
UV triangle → 3D → mirrored → nearest triangle → UV, with the placement undone first and
redone after (the UVs hold the artwork unplaced: without that the dog's paw pads landed
~10 px off at 97%). The first-selected line's side is copied; loops pair by least total
centroid distance (brute force up to 7), other points slide onto the copied lines.

LDraw parts already split for patterns (235 subfiles in the library are titled "... without
Patternable Surfaces/Areas/Faces", often "- Half"; 11575's `s\11575s00.dat`): `partcut` keeps such a
subfile as a reference and never prints on it, so the pattern goes on the patternable subfiles beside
it, as the library's own `11575p01` does (the poodle print: 84 printed triangles instead of 1421).
Its triangles are in `Cut.structure` so the fit's coverage still counts them; the entry lists them in
`unpatternable`. Print on the structure itself is dropped. autoparts `VERSION` 9 refits for this.

## Gotchas

- Whole-part "Paint" prints (no `VME_` object of their own) are laid over the Shell and
  every `Exp_ColorChange_N` together: multi-colour moulds split one UV atlas across them
  (112233, a fish head, has its mouth on `_3`). Builder app meshes may also carry a second
  UV set, kept in the OBJ as `#vt1` comment lines; where it differs, the print decides which
  set it is on (`autoparts.second_uv_set`: 69962, a dog, uses UV1; 3819_R, an arm, UV0, its UV1
  being UV0 mirrored) and the faces entry says so with `@uv1` ("Shell@uv1").
- LDraw winding: faces are built CW (positive shoelace area in image px, CW
  seen from outside), and lines copied from CCW parts (e.g. 973.dat plain
  quads) are flipped to CW (`surfaces._flip`). `ldraw_out.part_text` writes
  `BFC CERTIFY CCW` and reverses every type 3/4 line on the way out
  (`ccw_line`), so keep everything internal CW and never write face lines
  around part_text.
- Image orientation for tiles: image top = +Z (back), image left = −X.
