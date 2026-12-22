# Symmetric patterns: research and plan

LDraw authors asked whether tex2ldraw can write symmetric patterns the way the
library does them: one half of the pattern in a subpart, referenced twice from the
part, once as it is and once mirrored. This note covers how the official library
does it today (measured on the local library, updates up to 2026-07), what that
means for tex2ldraw, a plan, and the questions that need answers first.

## 1. What the library does

Scan: every `parts/*.dat` file whose type 1 lines reference the same `s\` file
once with a positive determinant and once with a negative one, where the subfile
has faces in a colour other than 16/24 (a pattern subpart, not plain geometry).

**How common**

- 1,034 of 9,083 pattern parts (11 %) use a mirrored pattern subpart (1,215
  part/subpart pairs, 1,012 distinct subparts).
- It is getting more common. Parts by release year: 2012: 36, 2019: 34,
  2020: 111, 2022: 107, 2023: 70, 2024: 236, 2025: 225, 2026 (to July): 103.
- Families tex2ldraw writes:

  | Part | With mirrored half / all patterns |
  |---|---|
  | 973 torso | 113 / 776 |
  | 3626c head | 35 / 191 |
  | 98138 round tile 1x1 | 24 / 239 |
  | 3068b tile 2x2 | 18 / 256 |
  | 3069b tile 1x2 | 9 / 200 |
  | 75902 shield | 9 / 15 |
  | 3846 shield | 7 / 32 |
  | 4150 round tile 2x2 | 7 / 34 |
  | 3816c / 3817c legs | 0 / 108, 0 / 107 |

- 33 of these subparts are yours, for example `3626cp0y` (2026-07). Its subpart
  history has `[MagFors] unified vertices, corrected condlines`: the reviewer
  fixed the seam by hand. That is the work this feature should do automatically.

**Transform**

- Mirror matrix `-1 0 0 0 1 0 0 0 1` (X mirror at the origin): 1,021 uses.
  777 pairs are exactly "once plain, once X-mirrored, no offset". That is the
  head/torso/1x2 tile case, and the one to start with.
- Z mirror `1 0 0 0 1 0 0 0 -1`: 204. Diagonal mirrors (`0 0 ±1 0 1 0 ±1 0 0`,
  square tiles): about 140. A few rotated or tilted ones (slopes, dishes).
- Repeated more than twice: 3068bp1d uses 8 copies (the full symmetry of a
  square: 4 rotations x mirror), 98138p0s uses 8, 4150ps1 uses 16.
- No `BFC INVERTNEXT` is needed. The BFC spec says a negative determinant
  flips the winding by itself. Only 2 of the 1,215 put INVERTNEXT before such a
  line, and they are rotations, not mirrors. tex2ldraw's own flattener already
  handles this (`ldraw_lib.py:222`), so the 3D view will draw it correctly.
- The type 1 line is colour 16 in 2,759 of about 2,900 uses.

**Subpart file**

- Name `<part>s01.dat` (845 of 1,215; the rest are older names or shared ones).
- Title `~<parent title> - Half` (464 end in "Half"; others "Quarter", "Side").
- Header `!LDRAW_ORG Subpart ...`, `BFC CERTIFY CCW`, same author and licence,
  no `!CATEGORY` or `!KEYWORDS`.
- A two-sided part keeps **one** subpart with both sides' halves
  (`973pyhs01` has `// Back` and `// Front`).
- 131 subparts are shared by several parts (4150p21s01 by p21 and p22; your
  `3918p01s04` by 3918p01-p04).
- Which half: 540 subparts hold x >= 0, 233 hold x <= 0, 4 straddle.

**The seam (x = 0)**

- 809 of 1,007 subparts have face vertices on x = 0, so the two halves share
  vertices at the seam.
- 141 subparts have edge or conditional lines lying on x = 0. Those are drawn
  twice (the mirror puts the copy on top of the original). 117 parents hold the
  lines on the axis instead, which is the cleaner choice.
- **Regions that cross the axis.** Measured on the 677 parts that use exactly
  one plain and one X-mirrored copy at the origin:
  - 470 cut every crossing region at x = 0 and put both halves' pieces in the
    subpart (faces with an edge on x = 0). All 31 heads work this way.
  - 128 mix the two: they cut, but keep some faces whole in the parent where
    those faces span the axis.
  - Only 48 keep crossing faces whole and never cut.
  - The faces kept whole are mostly faces that are their own mirror image, so
    no seam is needed (1,014 such faces, half of them colour 16): a triangle
    with its tip on the axis and a level base, or a trapezoid between two
    level edges. The other 1,384 crossing faces are not symmetric, and are the
    asymmetric print (logos, text) or an uneven triangulation.
  - In `3069bp69` the black smile is cut at x = 0 (its quads have two vertices
    on the axis), while the background has four symmetric triangles and quads
    across the middle in the parent and the rest of it in the half.
- 176 parents have their own faces crossing x = 0: these are the "polygons that
  join the split". `3069bp69` (black smile) has 4 base-colour faces across the
  middle, and both halves of the smile in the subpart. `973pyh` keeps the
  Ferrari logo and the tricolour flag (not mirror-symmetric) in the parent and
  everything symmetric in the subpart.

**Rules and reviewer opinion**

- Library requirements: only subparts containing studs must not be mirrored
  (the logo would be reversed). Nothing else forbids mirroring.
- Forum thread "Subfile for pattern" (2024): Chris Böhnke says a mirrored half
  is the usual default, and cutting shapes along the axis just to subfile them
  should be avoided. Magnus Forsberg chooses mirror or rotation by what
  symmetry the part has and keeps one subfile reference where he can. There is
  no fixed rule; reviewers judge each part.

## 2. What it means for tex2ldraw

- **The axis is known for the parts that matter.** Head: texture column 256 is
  x = 0 (`LEGO_HEAD.cu`), and the 8 segments over 180 degrees put a cell
  boundary on x = 0. Torso: front column 256.23, back 255.51 (`LEGO_TORSO`),
  with a tiny shear. Flat tiles: the image centre.
- **Generic UV parts** (`lego_parts`, autoparts) are a different case: LEGO's UV
  layout need not be mirror-symmetric, and the part's mirror plane may not be
  x = 0. These should stay out of the first version.
- **Symmetry has to be imposed before tracing.** Today the pipeline goes labels,
  then chains, then simplified chains, then polygons, then faces. If the two
  halves are traced and simplified separately they will never match exactly.
  The labels should be made symmetric, chains split at the axis, one half
  simplified and the other half mirrored from it.
- **Mirror in LDraw coordinates, not texture pixels.** The torso affine is not
  exactly symmetric (256.23 vs 255.51, shear -0.0075). The half should be mapped
  to LDraw, and its copy made by x -> -x there. Parent faces on the copied side
  should take their seam and border vertices from that mirrored set, so the
  part stays watertight to the written digits.
- **Saving more than one file already works**: stickers write extra parts beside
  the main one (`stickers.extra_parts`), so the save path can do this too.

## 3. Plan

**Phase 1: detection (no change to output)**
- For each side: compare the quantised colour image with its mirror about the
  side's axis. Report the share of opaque pixels that match, and mark each
  region as symmetric when it and its mirror image overlap well enough.
- Try the axis a few pixels to either side, to tell "not symmetric" apart from
  "symmetric but printed off-centre".
- UI: a "Symmetry" line in the side panel ("Mirror: 97 % match") and a
  mismatch overlay in the 2D view.

**Phase 2: symmetric mesh**
- Choose the master half. Regions in the symmetric zone get the master's labels
  on both sides. Regions in the asymmetric zone (text, logos) stay as they are.
- Make the axis crossings forced chain junctions, simplify the master side and
  mirror it.
- Sort each region into one of four kinds:
  1. Master half, symmetric: goes into the subpart.
  2. Its mirror: no output (the mirrored reference draws it).
  3. Crossing the axis: the user picks for each region, in the 2D view:
     - **Cut** (default, as the library mostly does): split at x = 0, with the
       master piece in the subpart.
     - **Bridge**: the strip around the axis is built from faces that are their
       own mirror image and goes in the parent. The rest of the region is cut
       into the subpart. This is the `3069bp69` background.
     - **Whole**: the entire region goes in the parent, unsplit.
     For Cut and Bridge, the region is triangulated on the master side only and
     mirrored, so the two sides always match.
  4. Asymmetric: in the parent.
- Primitives: one wholly in the master half goes in the subpart. One centred on
  the axis goes in the parent.
- Conditional and edge lines: those inside the half go in the subpart. Those on
  the axis, or between a face and its own mirror, go in the parent, once.

**Phase 3: output and UI**
- Write `<part>.dat` with `1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\<part>s01.dat` and
  the `-1` copy, plus the parent faces. Write `s\<part>s01.dat` with the
  subpart header and both sides' halves.
- Number the subpart with the first free `sNN` in the library and the output
  folder, the same way sticker shortcut numbers are picked.
- Text view: a tab for the subpart. 3D view: flatten with the generated
  subpart in memory. The score and mesh check run on the flattened result, so
  they compare like for like.
- 2D view: colour regions by where they end up (subpart, mirror, parent).
  Clicking a region switches it between "whole in parent", "cut at the axis"
  and "asymmetric".
- Vectors view: edits on the master half are mirrored as you make them.

**Phase 4: later**
- Z mirror and the square-tile symmetries (2 or 4 rotations, with or without
  mirror) for 3068b, 3070b, 98138 and 4150.
- One subpart shared by several parts of the same decoration family.
- Generic parts where a mirror plane can be proved from the UVs.
- Possibly: find symmetry in an existing .dat and split it into a half plus
  the parent (depends on question 1).

**Status (2026-10-19):** phases 1 to 3 are built for the X mirror on heads,
torsos and flat tiles (`symmetry.py`, UI checkbox, `--symmetry`), with Cut for
every crossing region and the half at x >= 0. The 2D view shows where faces
end up and a click switches an area between symmetric and kept as printed;
the subpart takes the first free `sNN`. Not built yet: Bridge / Whole for
crossing regions, mirrored editing in the Vectors view, the batch, and
phase 4.

## 4. Open questions

Answered (2026-10-19):
- Input: symmetry is detected on the texture, and the output is the mirrored
  subpart. Existing .dat files are not split.
- Selecting what joins the split means the regions that cross the axis.
- Almost symmetric prints: force symmetry, copying the master half over the
  other side where it matches. What doesn't match stays in the parent.
- First version: X mirror on heads, torsos and flat tiles.

Still open:

1. **Crossing regions default.** Cut for all of them, the way most library
   parts and all heads do it? Or Bridge automatically when the strip across
   the axis can be covered by a few symmetric faces?
2. **Force threshold.** Above what match (say 90 % of opaque pixels) should the
   tool offer symmetry? Should the UI show what the forcing changes (the pixels
   rewritten on the copied side)?
3. **Which half** goes in the subpart: always x >= 0 (two thirds of the
   library), or the better-printed side of the texture?
4. **Two-sided parts**: one subpart holding both sides' halves (like 973pyh), or
   one per side? And when only the front is symmetric, should the back go in
   the parent?
5. **Axis lines** (type 2/5 on x = 0): always in the parent?
6. **Naming**: `s01` with the title `~<title> - Half`, or something the authors
   want instead? Which authors asked, and do they have their own conventions
   (for example Magnus Forsberg's "everything in one s01")?
7. **Asymmetric parts inside a symmetric print** (text, logos): in the parent,
   or in a second subpart (`s02`, the structure Chris Böhnke prefers)?
8. **Default**: suggest symmetry automatically when detected, or keep it off
   until the user turns it on?
9. **Batch and CLI**: should `tex2ldraw.batch` and the CLI get it too
   (`--symmetry auto|off`), or only the UI for now?

Sources: [Library requirements](https://library.ldraw.org/documentation/3),
[BFC spec](https://www.ldraw.org/article/415.html),
[forum: Subfile for pattern](https://forums.ldraw.org/thread-28553.html).
