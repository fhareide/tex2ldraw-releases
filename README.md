# Tex2LDraw

Converts decoration textures (PNG, transparent background) into LDraw
pattern geometry: coloured triangles/quads on the part surface, snapped to
LDraw colour codes, with shared edges so the mesh has no cracks.

**Just want to use it?** [Download the app](../../releases/latest)
for Windows, macOS or Linux.

The released apps have two things that are not in this repo: `lego-bridge`, a closed-source program that
fetches from LEGO's Builder app, and a small set of LEGO's own meshes. From source, everything else works:
your own images and photos, custom parts, Lego Digital Designer, Rebrickable, projects and review.

Not affiliated with the LEGO Group.

Supported parts: flat tiles (1x1 .. 2x4), minifig torso 973 (front/back,
clipped to the torso outline), minifig head 3626c (front/back, cut along
the 16-segment cylinder facets and the rounded rims), and the parts in
`lego_parts.SPECS`, mapped straight from LEGO's decoration UVs: minifig hips
3815b, legs 3816c/3817c (front + side), arms 3818/3819, round tile 98138, Duplo head 47206
and torso 47392, round brick 3062b, slope 85984, shields 75902/3846,
statuette 90398, Duplo curved brick 98223, tail 6239, bricks 3004/3622/
3003/3005/3245b, Duplo bricks 31110/76371/3437, tile 4162 and plate 6180.

**Every other design** in the texture folder that has an original geom OBJ
(by design number, or for newer `VME_112…` designs by the item number in
`data/design_items.json`) is fitted the first time one of its textures is
opened, then cached in the settings folder (`autoparts/`). When the LDraw
library has the part (same number, or with an a–e suffix) the print is cut
into it like the parts above; otherwise the part is built from the original
geometry: the shell as plain triangles (with type 5 lines on its curves) and
the print on LEGO's own surface, mapped by its exact UVs. Whole-part "Paint"
prints use the shell's own UVs.

**Change fit…** (under the part list) shows both sides of a fitted design side
by side and pins either. The **original part** is the OBJ the geometry and the
print's UVs come from: the list holds every OBJ in the original geom folder,
the Builder app's folder and the LDD folder, each labelled with which it came
from, so a design can be built from another source's mould. The **LDraw part**
is what the print is cut into, or **Original geometry** to build it from the
OBJ. Leave either on Automatic to let the fit choose it. Your choices are kept
in the settings folder (`autoparts/overrides.json`) and each refits on its own.

LEGO reworks a mould's mesh now and then, sometimes with a new texture layout. A
print made for a revision laid out differently from the mould's OBJ gets that
revision's mesh, fetched when it is opened, and is a part of its own: 87610 for
revision L is `87610-revl.dat`, with its own shared base (`revisions.py`). **Mesh
revision** in the same dialog overrides the choice for one print
(`autoparts/revisions.json`). The torso, the head, the tiles and the parts listed
above have one mapping for every revision.

**Custom parts**: **+ Add part → Your own image or mesh** takes an image, a mesh
or both. An image on its own is converted as a flat tile. A mesh is an OBJ with
UVs, the objects that carry prints (each named as a face) and optionally an
LDraw part to fit it to; it then appears in the part list, and with an image
too that image opens on it. Custom parts are kept in the settings folder
(`custom/`).

**From a photo**: **+ Add part → Photo of a part** straightens a photo of a printed flat face by its
four corners (`photo.py`). The part is picked from a list of tiles, bricks, panels, slopes, signs and others with
one flat print face, and the print goes on that face of the real part (`flatparts.py`; the list is made from the
LDraw library by `python -m bench.make_flat_parts`). A Rebrickable link or part number gets the picture, the part
and its keywords through Rebrickable's API, and tells when LDraw has the print already. All its pictures can be
picked from, with your own photos beside them; a render of the LDraw part is never picked by itself. Rebrickable's API leaves out some photos its page has: a button opens the page, to copy one from. Clicking each colour
once, the bare plastic too, reduces the picture to those (no noise, no soft edges); **16** beside the
plastic's colour in the colour list then makes it the part's own. A blurry photo can
go through Google's Nano Banana in between. Without a Gemini API key the dialog gives the picture and the
prompt to use in the Gemini app, and loads the result back into the same frame. With a key
(`nanobanana.py`; kept in the keychain, or `GEMINI_API_KEY`) one button does it, at Google's price per
picture. Nothing is sent until that button is pressed. 

**Minifig heads** are unrolled instead of straightened (`photo_head.py`). The head's outline tells where the
camera was, and the face, mostly the same left and right, how far the head is turned; sliders put it right. One
photo rarely shows all of the front, so photos from other sides can be added, up to 12 (file, drop or paste, several at once): each is
matched to the ones already there and fills in what they don't show. What no photo shows can be mirrored from the
other side, else the colours at the edge go on. Only the front is printed. Other curved parts aren't supported here.

Similar colours always merge: clusters that snap to the same LDraw colour
(or sit within a few ΔE of each other) become one.

How a texture lands on a torso or head is the "projection" (`--projection`,
or the picker in the UI):

- `lego` (default, "Original projection" in the UI): the original decoration
  mapping, fitted once from the original geom UVs in
  `GeomDump\OBJ\3626.obj` / `3814.obj` and stored in `surfaces.py`. Heads are
  an unrolled cylinder, so prints keep their scale around the sides; torsos an
  affine map onto the flat front. All head textures share one mapping, as do
  all torso textures, so nothing is read from the original geom at run time.
  `python -m bench.fit_lego_projection` refits the numbers.
- `classic`: the earlier calibrated guesses (straight-on projection for heads).
- `geomdump` ("Refit from original geom UVs"): refit live from the texture's
  original geom OBJ.

The UI's 3D tab shows the part exactly as it will be saved, base subparts
and edges included, flattened through the LDraw library. It draws like
LDView: **Smooth** shades curved surfaces continuously across edges that carry
conditional (type 5) lines and keeps type 2 edges hard, **Conditional lines**
draws type 5 lines where they form an outline, and the colour menu switches
to **Random colours** (one per top-level line, to see the triangulation) or
**BFC** (green front, red back, blue where the winding is unknown).

The **Part** box over the 3D view lists what the file is made of: the base
part's subfiles, a symmetric print's half (drawn as is and mirrored), and for
each printed side its faces, primitives and edges, plus the conditional lines.
Hover a row to highlight it, untick it to hide it, click its name to show it
alone. It is hidden in **Minifig** mode, where the minifig box takes its place.

When the texture's original geom OBJ exists, **Original model** shows the
original part with the original textures on its UVs, fitted into the LDraw
part's frame.
**Side by side** shows both with one camera, **Overlay** blends them (Blend
slider). These settings are remembered.

Colours come from `%USERPROFILE%\Documents\LDraw\LDConfig.ldr` (override with
`LDRAWDIR` or `--ldconfig`).

## Standalone app (no Python needed)

Download them from [Releases](../../releases/latest):

- **Windows**: `tex2ldraw-<version>-windows.exe`. Double-click it. SmartScreen may warn
  about an unknown publisher: More info → Run anyway.
- **macOS** (Apple silicon): `tex2ldraw-<version>-macos.dmg`. Open it and drag Tex2LDraw
  to Applications. The app is not signed by Apple, so the first start is
  blocked: open System Settings → Privacy & Security and click "Open Anyway",
  or run `xattr -dr com.apple.quarantine /Applications/tex2ldraw.app`.
- **Linux**: `tex2ldraw-<version>-linux-x86_64.tar.gz` holds one `tex2ldraw` binary.

A packaged app updates itself: when a newer release is out, **Update now** in the update
message downloads the file for your system, checks it against the size and SHA-256 GitHub
gives for it, puts it in the running app's place under the name it already has (so the
`.exe` keeps whatever you called it) and starts it again; the old version is moved aside and
deleted at the next start (`tex2ldraw/updates.py`). **Download** still gets the file in the
browser. Where the app cannot change itself, the message says why and only offers the
download: a folder it cannot write to, or on macOS an app started from the disk image or
from Downloads (move it to Applications first).

The editor opens in its own app window (pywebview: WebView2 on Windows,
WebKit on macOS); closing it quits. On Linux, or wherever no webview is
available, a small window (Open in browser / Quit) appears and the editor opens
in the browser instead. LEGO's meshes of the supported parts (`samples/`) and three.js are
built in, so it works offline. The LDraw library is not included: download it from
[ldraw.org](https://library.ldraw.org/updates?latest); the first start asks for it in Settings. Output goes to `Documents/tex2ldraw` unless you
change it.

The version is shown at the right of the top bar. Errors go to `logs/` next to the
settings file (`%APPDATA%\tex2ldraw` on Windows, `~/.config/tex2ldraw` elsewhere):
`errors.log` has each error with its stack trace and the requests before it,
`requests/` the last 20 failed requests whole (their settings and edited vectors, so a
failure can be replayed), and `output.log` the packaged app's console output. Error
messages in the page end with where they happened (`StopIteration (at mesh.py:527 in
ring)`). **Report a problem** in the top bar zips the logs, the version, the settings,
the open project's `project.json`, the textures and save request of the part open in the
panel, and a note into the Downloads folder, to attach to an issue
(`tex2ldraw/errlog.py`).

To build one yourself on the platform you want it for:

```
pip install -e ".[build]"
TEX2LDRAW_WITHOUT_LEGO=1 pyinstaller --noconfirm --workpath packaging/build --distpath dist packaging/tex2ldraw.spec
```

(In PowerShell, run `$env:TEX2LDRAW_WITHOUT_LEGO=1` first.) That app has everything but LEGO's Builder app.
The released ones are built after `python packaging/get_lego_bridge.py`, which fetches `lego-bridge` and
LEGO's data for those with access to them.

## Install and run from source (any computer)

You need Python 3.10 or newer (python.org; on Windows tick "Add python.exe
to PATH") and an LDraw parts library (https://library.ldraw.org).

1. Copy or clone this folder anywhere.
2. Windows: double-click `run.bat`. macOS/Linux: `./run.sh`.

On macOS:

```
brew install python python-tk     # or the python.org installer, which already has Tk
cd tex2ldraw
chmod +x run.sh                   # only if git lost the execute bit
./run.sh
```

`./run.sh` opens the same app window as the standalone app (pywebview is
installed with the dependencies; after pulling, run `./run.sh --update` once).
`python-tk` is only needed where no webview is available. For the LDraw library, download `complete.zip` from
library.ldraw.org and either pick the zip itself in Settings (it is read as it is, no unzipping; one in
`~/Documents` or `~/Downloads` is found automatically) or unzip it to `~/Documents/LDraw`.

The first start creates a private environment in `.venv` and installs the
dependencies (a minute or two), then opens the UI in your browser. Later
starts take a few seconds. After updating the code, run `run.bat --update`
once to refresh the dependencies.

On first start the **Settings** dialog (also the ⚙ button above the texture
list) asks for:

- **LDraw library**: the folder holding `LDConfig.ldr` and `parts`, or
  `complete.zip` as downloaded from library.ldraw.org (**Zip…** picks it).
- **Unofficial parts** (optional): the Parts Tracker's unofficial parts, a
  folder with `parts` and `p` or `ldrawunf.zip` as downloaded. Without a
  setting they are found in the library's own `unofficial` folder (or the
  zip's), or as `ldrawunf.zip` next to `complete.zip` or in the library
  folder. Official files always win over unofficial ones of the same name;
  written patterns only ever use official primitives.
- **Single parts folder**: where Save writes single parts
  (`Documents/tex2ldraw/Single parts`).
- **Projects folder**: where every set and project you add gets its own folder,
  with its parts in `parts` (`Documents/tex2ldraw/projects`). Those you have
  already stay where they are;
  the Save box shows which folder a part goes to, with **Open** to show it.
- **Rebrickable** (optional): which LDraw part a LEGO part is. Parts fitted on
  first use go to the LDraw parts Rebrickable lists for the design (its
  `external_ids`) rather than a guessed `a`/`b`/`c` suffix. The Builder app list
  marks the elements your LDraw library already has ("in LDraw: 973p01.dat").
  A dashed "LDraw 27152p01?" is a part of the same BrickLink number that was made
  for another Rebrickable print: compare the two before you make it.
  The texture list shows Rebrickable's part names.
  Without a key, this comes from a snapshot shipped with the program
  (`data/rebrickable_ldraw.json`, rebuilt with `python -m
  bench.make_rebrickable_dump`). With your own key the data is live: type your
  Rebrickable username (only used for the link) and **Get key on
  rebrickable.com** opens your Settings → API page
  (`rebrickable.com/users/<name>/settings/#api`) in your browser. Log in there,
  generate or copy the key and paste it into the app. The app never sees your
  password. The key is kept in your system keychain (Windows Credential
  Manager, macOS Keychain), or only until you quit where there is none.
  `REBRICKABLE_API_KEY` also works. Live lookups are cached in the settings
  folder (`rebrickable/parts.json`). Part geometry always comes from the LDraw
  library.

Prints and LEGO's own meshes are the ones the app fetches (**+ Add set**, **+ Add part**) or imports itself;
PNGs can also be dropped on the page. The app reads no folder of your own for them: a mesh
of the same number kept elsewhere could be an older one, without what the app needs of it.
The released apps bring the meshes of the supported parts and the 40 designs with the most textures
(`samples/GeomDump/OBJ`); they are not in this repo.

Browse… opens a folder dialog. Folders left at their defaults
are not written to the settings file. The settings are kept in
`%APPDATA%\tex2ldraw\settings.json` (`~/.config/tex2ldraw/settings.json` on
macOS/Linux).

Developers can also `pip install -e ".[dev]"`, which provides the
`tex2ldraw`, `tex2ldraw-batch` and `tex2ldraw-ui` commands.

## UI

```
.venv\Scripts\python -m tex2ldraw.ui            # --window, --no-browser, --review, --port N, --textures DIR, --ldraw DIR
```

Textures are grouped by part (supported parts first, biggest groups first).
Click a group to open or collapse it. A search opens every matching group
when it narrows things down. Pick a texture (the part is detected from the
design ID in the file name), change any detected colour to any LDraw colour,
tune detail/smoothing/corners/speck removal, and save the .dat. The other
printed faces of the same decoration (Back, Side, ...) are found
automatically. Switch between them with the face buttons (each keeps its
own colour changes and placement) and save them into one part.

When saving a curved part (heads, legs, ...), **Conditional lines on curved
prints** (off by default; `--cond-lines` on the command line) adds type 5
lines on every edge where the print follows a curve. Without it, the part has
the conditional lines of the plain part under the print, as LDraw's printed
parts do.

**Placement** moves the print on the part (Move right / Move down, in % of
the texture; the arrow pad nudges by 0.2%, or 1% with Shift) and scales it
(below 100% leaves a margin of part colour around it). The Original view
moves with it, so the overlay keeps lining up. On the command line the same
controls are `--offset X,Y` and `--scale PCT`.

**Triangulation** (`--triangulation` on the command line) decides how each
colour area is split into faces. Its outline is the same either way, so
neighbours still share their edge vertices:

- **Fewest faces** (default): triangles only between the outline's own
  points (constrained Delaunay, the best shapes those points allow), then
  merged into quads. A round area can only become fans of long thin
  triangles this way.
- **Beautify**: adds as few points inside an area as it takes to avoid
  those fans. Points that don't help are dropped or merged into one, and the
  ones left move to the middle of their neighbours, so a plain disc becomes a
  fan from its centre like LDraw's `4-4disc`. Face count stays about the same
  (the 98138 sample with a disc in it: 132 either way). Thin bands between two
  outlines keep their thin triangles, since only new outline points could
  help there.

**Use disc / ring primitives** (off by default; `--prims` on the command
line and in the batch) writes round shapes the way hand-made LDraw patterns
do: an area that is a circle or ellipse becomes one `4-4disc.dat` line, and
a band between two circles with the same centre becomes `4-4ringN.dat`
(inner/outer radius N/(N+1)). Where no single ring has the band's ratio, two
stacked rings whose ratios multiply to it are used, as LDraw authors do
(0.58 = `ring2` x `ring7`). Neighbouring areas use the primitive's own
vertices, so the mesh stays crack-free. It only applies to flat areas
(tiles, flat stickers, flat cells of other parts). Areas that are not a
whole disc or ring stay triangles.

**Resolution** (under the checkbox; `--prim-segments` on the command line)
picks the primitive set:

- **Auto high, 16/48** (default): 16 segments, or 48 (`48\4-4disc.dat`) for
  big shapes where 16 straight edges would show.
- **Auto low, 8/16**: 8 segments (`8\4-4disc.dat`) for small dots, 16 for
  bigger shapes. A ring size `p\8` doesn't have moves up to 16.
- **8, 16 or 48 only**: just that folder (`p\8`, `p`, `p\48`). A ring the
  folder lacks stays triangles (`p\8` has few rings).

On the 169 official 1 x 2 tiles (`python -m bench.official --prims`), Auto
high keeps the same accuracy and speed and writes fewer lines.

**Symmetric: half in a subpart, mirrored** (off by default; `--symmetry` on
the command line) writes a symmetric print the way many library patterns are
written: one half in a subpart, `s\<name>s01.dat` (title `~<title> - Half`),
which the part draws twice, once as it is and once mirrored
(`1 16 0 0 0 -1 0 0 0 1 0 0 0 1`). It works on heads, torsos and flat tiles,
mirrored at x = 0. The half at x >= 0 is traced once and its mirror image is
made from it, so the two sides match exactly and meet at the middle without
gaps. Parts of the print that have no mirror counterpart (text, logos,
uneven wrinkles) stay in the part as printed; everything else is made
symmetric (the Result panel says how much was changed). Areas that cross the
middle are cut there. A front and back go into one subpart. The Result panel
shows how well the print matches its mirror image, and whether it matches
better a few pixels to the side (printed off-centre). Saving writes the
subpart into the `s` folder next to the part; the Text view shows it as its
own file. Primitives are not used with it, and hand-edited vectors turn it
off.
In Result and Side by side, the mirror line is dashed, the mirrored copy is
hatched and what stays as printed is orange. Click an area to switch it: an
orange one is made symmetric (copied from the other side), any other is kept
as printed. Nothing kept is mirrored: the area around it (the background
holding an eyebrow) stays in the part as printed too, whole, and fits around
the mirrored areas. Where a kept area's mirror place runs into something that
would otherwise be mirrored (an eyebrow over the other eye's lashes), that
stays as printed as well: it is red, and the Result panel says how much of
the print could not be mirrored, or that nothing could. Tiny kept slivers
that would cost a whole area like this are made symmetric instead, unless
you chose to keep them. Only the rows (and the head's cells) that hold a kept
area stay in the part this way: the surface is cut just above and below them,
so the rest of the face is mirrored. The subpart only holds what the print
touches: unprinted cells go into the part, on a head as the library's
cylinder and rim primitives (`1-8cyli`, `t04o6250`, …), on a torso or tile as
a few plain quads round the print. Without Symmetric, a head's unprinted
cells are written as primitives too. The choices are
saved with the part; **Reset** next to "Chosen by hand" clears them. The
subpart takes the first number (`s01`, `s02`, …) the LDraw library doesn't
have; a part saved before keeps its own.

With it off, a print that matches its mirror image 90 % or more gets a
small prompt under the preview, "This print is nn% symmetric. Enable
symmetry?", with a button that turns it on.

While an update is running, a "Working…" overlay covers the viewport.

In Side by side, Overlay and Result the wheel zooms (both sides together),
right-dragging (or middle-dragging) pans and a double-click zooms back out.

**Vectors** shows the outlines the faces are built from over the original
image. Neighbouring colours share one outline, and yellow points are where
three or more colours meet. Drag a point to move it (a yellow one moves every
outline that ends there), double-click a line to add a point, and select a
point and press Delete to remove it. Select a point and Ctrl/Cmd-click a
second one, then M merges them or S straightens the line between them. The
wheel zooms (out to the whole image), right-dragging (or middle-dragging) pans, Ctrl/Cmd+Z undoes and Shift+Ctrl/Cmd+Z redoes (per texture
and side, while the app is open). Points on the image border only
slide along it. After the first edit the faces are built from your outlines
instead of being traced. They are saved with the project part, and the
tracing and placement controls are locked until **Discard vector edits**
(colour changes still apply). Discarded edits are kept: **Restore edits** (or
Undo) brings them back. An edit that makes outlines cross turns those
regions red, and Save waits until they are fixed.
Click a line to select it, drag a box to select the lines wholly inside it,
and Ctrl/Cmd-click (or Ctrl/Cmd-drag) to add or take out more; Esc clears.
To copy an eye to the other side, select it (a box round it takes what is in it
too), then **Mirror ⇠** (the right side onto the left) or **Mirror ⇢** (the left
side onto the right). The other eye becomes its mirror image across the part's
middle, colours and all; where there is none, it is made. If something else is
in the way there, remove that first. Shapes over the middle, or on both sides
alike, become symmetric: a loop over the middle becomes its half and that half
mirrored, and other points slide onto the mirrored lines, so no area tears.
**Shift**-click mirrors across the selection's own middle instead, which makes
one shape on the side of the part symmetric.
**Mirror on part ⇄** mirrors through the part itself instead, for two print
areas that are apart in the texture (an animal's two paws): select both, the
one to copy first. Each point goes onto the part by its UVs, across the
part's middle, and back into the texture where the other side's UVs put it.

**Text** shows the .dat exactly as Save will write it (for a sticker, also
its formed copies and shortcut). Header lines follow the **Header** fields
in the Save box, and editing a header line in the text updates the field.
Author, LDraw username and licence are remembered for every part. Category,
keywords, help and history are remembered with the project part. The app
adds `Set <number>` and `Rebrickable <part>` keywords itself where it knows
them, and an unset category is taken from the base part. Other edits (faces,
lines) apply to the next save and to the 3D view only. If a setting changes
after you edit, the text says so and **Regenerate** applies it.

Parts are written `BFC CERTIFY CCW`, as the LDraw Part Tracker wants for new
parts.

## Command line

```
.venv\Scripts\python -m tex2ldraw input.png -o 3069bpX.dat --tile 2x1 --base s\3069bs01.dat --preview out.png
.venv\Scripts\python -m tex2ldraw front.png --surface torso-front --back back.png -o 973pX.dat
.venv\Scripts\python -m tex2ldraw face.png --surface head-front --back back.png -o 3626cpX.dat
.venv\Scripts\python -m tex2ldraw.batch "G:\...\Texture2D" -o out\parts --parts tiles,torso,head,hips,legleft,legright --preview
```

The batch pairs Front/Back textures of the same decoration into one part.

For the `lego_parts` parts, the LDraw triangles lying on a GeomDump
decoration face become the print surface, each corner placed by LEGO's UVs.
The rest of the part stays as library references, and only subfiles holding
printed triangles get inlined. `python -m bench.fit_lego_parts` refits
`tex2ldraw/data/lego_parts.json`. Adding a part takes one `PartSpec` line
plus a refit.

```
.venv\Scripts\python -m tex2ldraw legs.png --surface legleft-front --also legleft-side=side.png -o 3817cpX.dat
```

## Single parts, sets and projects

The left panel opens on **Home**. **Single parts**, always at the top, keeps the
prints you added one by one; below it each set you added is a card. Click one to
see its parts as pictures: **Missing** (LDraw doesn't have the part and you
haven't saved it), **Saved by you** and **In LDraw**. **Next missing** opens the
next one to make. The search above finds a set or a part on any of them.

- **+ Add set** opens a window to find a set. Its printed parts that LDraw lacks
  are ticked; change that as you like and press **Add set and fetch … parts**.
  Parts you leave out are still listed, and fetched when you click them.
- **+ Add part** opens the same window for one part in any set: search, then
  **Add**. A part by design and decoration ID, a photo, your own image or mesh
  and Lego Digital Designer are in that window too.
- **⋯ → Remove from list** takes a set or a part off the list when you are done
  with it, with **Undo**. Nothing is deleted from your computer, and adding it
  again brings its settings back.
- **All textures**, at the bottom, is every texture on this computer. **Add to
  Single parts** under Save keeps one you opened there.

Each part remembers its colours, placement, part and file name as you work. A
part marked **!** was changed since it was saved, or its `.dat` or textures are
gone. Work is kept in two folders in `Documents/tex2ldraw`, which **Settings**
can change: `Single parts` has the single parts, and `projects` has a folder for
each set or project, with its saved parts in `parts/`.

A set is a project, and you can make projects of your own: **⋯** beside **Add
set** has **New project…** and **Open a project folder…**. A project is a folder
with a `tex2ldraw-project.json` that lists its printed pieces (one decoration on
one mould, i.e. one `.dat`), the settings last used on each, where each was
saved and, for a set, every printed part it has. Textures and OBJs stay where
they are; the project only names them. The projects on Home are listed in
`projects.json` next to the settings.

**Coming from 0.34.0 or older**: the first start looks for your earlier work and
puts it on Home. That is every project folder where you kept projects before, and
the `.dat` files you saved without one, which go under **Single parts**. Those saved
right in `Documents/tex2ldraw`, the default folder then, move to `Single parts` in
it with the files they use. Projects, and parts in a folder you chose yourself, stay
where they are. For work kept elsewhere, use **⋯ → Find earlier work…** beside
**Add set** and pick the folder. The old app didn't keep the settings of a part saved
without a project, so such a part opens with new ones, and saving it again keeps the
old file in an `earlier` folder. Now every part you save keeps its settings: one
opened from **All textures** goes on the Single parts list when you save it.

### Shared base: many prints of a part LDraw lacks

When two or more prints in a project are on the same mould that LDraw doesn't
have (an animal, say, built from LEGO's own mesh), its page and the
**Shared base** panel offer **Make shared base…**. The 3D view then shows the
part with only the areas the prints paint in colour: the triangles any print
touches, placed as each print is saved, split into separate areas. Untick a
print to leave it out, ✕ an area, or raise *Ignore specks*. **Make base** saves
it: the plain part once as `<mould>.dat` (one subfile without the patterned
areas, one per area), and every print of the mould is then saved against it,
replacing only the areas it paints. **Save all** saves every print of the
mould in one go with its own settings. A print that paints outside the base
says so; rebuild the base (Edit base) to take it in, then Save all again.

Click a triangle in the base view to add it to the patterned areas or take
it out (click again to undo). **Symmetric where the part nearly is** rebuilds
the base the same left and right wherever LEGO's mesh is close to it (points
may move up to the LDU you set, 0.5 by default): that zone shows light blue,
and its areas become mirror images of each other. With **Clicks: symmetry** a
click keeps a triangle as LEGO made it, or forces it in. A print saved on a
symmetric base is then checked area by area: where it matches its mirror
image (97% or more), it is written as a half drawn twice (or, for a pair of
areas such as two paws, as one drawn again mirrored), like the library's
symmetric patterns. The Shared base panel lists them with **Auto**,
**Mirror** (force it) or **Whole**, kept per print.

## Parts from the LEGO Builder app

The original textures and geometry come from LEGO's Builder app, asked through `lego-bridge`: a
closed-source program that the released apps include and this repo doesn't. Without it the
commands and windows below say that this copy can't fetch from the Builder app. To use one you have,
set `TEX2LDRAW_LEGO_BRIDGE` to its path. **+ Add set** in the UI lists the
sets that have 3D instructions there. Pick a set to see its printed parts, tick
the ones to fetch and press **Add set**, or fetch one part under **+ Add part** by design and decoration ID
(`3626` + `1000023`; add `;N` for a given revision, otherwise the newest).
Each mould becomes `GeomDump/OBJ/<design>.obj` (same layout as the GeomDump:
metres, `Shell` plus one `VME_...` object per decoration surface with its
UVs) and each decoration its PNG textures, both under
`builder-app/` beside the settings (`%APPDATA%\tex2ldraw`; installs from before 0.20.4 keep the output folder they used, and parts fetched into an older output folder or the default one are still listed from there). The texture list and the Original model view
search there as well as in your own folders (yours win when a file exists in
both), and nothing is written to your own folders.

The set list (the app's sets with their Rebrickable names) comes with the released apps, so opening the picker asks nobody. **Refresh from API** in the picker downloads it again (kept in `builder-app/cache/`). A set's instructions are downloaded once and kept until the next refresh. Part names come from Rebrickable's daily CSV downloads (no API key), pictures from LEGO's element renders and Rebrickable's set thumbnails; they are cached in `builder-app/cache/` and part names are refreshed weekly.

```
.venv\Scripts\python -m tex2ldraw.builder_app sets --q 755
.venv\Scripts\python -m tex2ldraw.builder_app parts 75575 --decorated
.venv\Scripts\python -m tex2ldraw.builder_app fetch 75575            # every printed element
.venv\Scripts\python -m tex2ldraw.builder_app fetch 75575 6430040    # one element
.venv\Scripts\python -m tex2ldraw.builder_app brick 3626 --deco 1000023
.venv\Scripts\python -m tex2ldraw.builder_app stickers 60423          # sticker sheets, where each sticker goes
.venv\Scripts\python -m tex2ldraw.builder_app fetch 60423 --stickers  # sheets too
.venv\Scripts\python -m tex2ldraw builder-app\stickers\6480908\107614_2.png   # -> 6480908b.dat
```

**Stickers.** Tick **Stickers** in the picker to list the set's sticker
sheets next to its elements. A fetched sheet goes to
`builder-app/stickers/<sheet element>/`: one texture per sticker plus
`sheet.json` (each sticker's shape and every place it is stuck). Each sticker
opens like a tile and is saved as a flat LDraw sticker in its own outline:
0.25 LDU thick, print on top, sides and underside colour 16, named after the
sheet's element and its number on the sheet (sticker 2 of 6480908 is
`6480908b.dat`), titled with its size in studs (`Sticker  1.0 x  3.7 with ...`).
Where the LDraw library has a sticker back of its shape, its sides and
underside are that subpart, as LDraw's own stickers are: a flat sticker
references `s\stickerback<ZZZ>x<XXX>.dat` (its size or 0.1 stud off, turned
for upright ones; LDraw's backs are nominal sizes, often 1 - 2 LDU bigger than
LEGO's shape, and the print fills the back's top), a formed one
`s\<part>bNN.dat` where that back lies where LEGO bends the sticker. The save
says which back each file uses, or why none; **On LDraw's sticker backs**
(`--no-backs`) off draws a 0.25 LDU body of its own instead. The backs come
with the library's 2025-08 update and later.
Transparent parts of a sticker's art are colour 16 like any print; remap them
(e.g. to 47 Trans-Clear) for clear stickers.

**Stickers of your own.** For a sticker you print yourself, pick **Sticker of your own
(outline from the image)** in the Part list. The image is the print, and its outline
(where the sticker is cut) is either **the print and a margin round it** (in LDU), or **a cut
line in one colour**: the colour your cutter's line is drawn in (with a tolerance for soft
edges). The sticker's edge then runs along the middle of that line, and the line is not
printed. **Image DPI** gives its size, **Thickness** is 0.25 or 0.5 LDU. The space between
the print and the edge is the image's clear part, colour 16 until you change it in the colour
list (white for white sticker paper, say). It is saved as a flat sticker like the sheets' ones
(on LDraw's sticker back when one has its shape and it is 0.25 LDU thick), titled with its size
in studs (`stickers.own_surface`).

Saving a sticker also writes, unless unticked:

- **Formed copies** where LEGO bends it over a curved part
  (`6480908fc01.dat`): on the part's LDraw sticker back when one fits (the
  print 0.25 LDU off the back's underside, LEGO's texture positions taken from
  its bent mesh), else the print on LEGO's bent mesh with a 0.25 LDU body; in
  the part's own frame, `0 !HELP` naming the part, as LDraw's formed stickers.
- **Shortcuts**, `<part>dNN.dat`: the LDraw part with every sticker the set's
  model sticks on one instance of it, category `Sticker Shortcut`. The number
  is the first one the LDraw library and the folder don't use; saving the same
  shortcut again keeps it. A shortcut names the other stickers' files as they
  will be saved; the save says which are not there yet.

The parts are placed through the part's original OBJ fitted to the LDraw part
(fetched with the sheet when missing); a part with no LDraw match gets no
shortcut, and the save says so. **Show it on its part in 3D** draws the
shortcut. The command line writes them next to the sticker (`--no-formed`,
`--no-shortcuts`, `--no-backs`).

Studs mostly aren't modelled in LEGO's meshes, so the OBJ gets them as an extra `Studs` object
(untick **Studs in OBJ**, or `--no-studs`, to leave them out).

Not everything is there: the app has no DUPLO.

## Prints from Lego Digital Designer

If you have LDD installed, its unpacked parts database is a second source,
offline and with no sets to pick through: 2,700 prints on 311 moulds, each
mould's geometry included. **LDD…** in the UI lists the designs that have
prints; pick one to see its prints as thumbnails, tick some and import.
Settings holds the folder (found automatically at
`%APPDATA%\LEGO Company\LEGO Digital Designer\db`).

```
.venv\Scripts\python -m tex2ldraw.ldd designs --q head
.venv\Scripts\python -m tex2ldraw.ldd import 3626 54580   # one print
.venv\Scripts\python -m tex2ldraw.ldd import 3070 --all   # every print on the mould
```

A design becomes `ldd/GeomDump/OBJ/ldd-<design>.obj`, in the same layout as
the Builder app's, and its prints `ldd/textures/`, both under the output
folder and both searched like the Builder app's. LDD prints are numbered `19`
plus the design (`3626` -> `19003626`), so they never clash with the Builder
app's `1100...` moulds of the same part, and a mould's other numbers (LDD
knows 3626 as 30011 and 88475 too) are tried when looking for the LDraw part.

LDD names a mould in capitals and its own words (`MINI HEAD`), so the design
number and those other numbers are looked up in Rebrickable's parts dump (the
one the Builder app's element names come from) and its name wins where there
is one: `Minifig Head`, for 188 of the 311 moulds. Rebrickable splits some
moulds into `3626a`/`3626b`/`3626c` where LEGO has only `3626`; the variants
differ in the stud or groove the number does not pin down, so what their names
agree on is taken as the mould's. Offline there are no names and LDD's stands.

LDD numbers a print but never names it, and the number turns out to be the one
LEGO itself files the printed part under: the `design_id` column of
Rebrickable's elements dump. So decoration `49610` finds part `3070bpr0199`,
`Tile 1 x 1 with Rainbow, Sand Red, Yellow, Dark Azure, Medium Blue, Dark
Purple, Cloud Print`, and the elements carrying it. A handful of decoration
ids collide with the design id of some unrelated plain part, so a match only
counts when the part number's mould is one the print actually goes on; that
costs no true match and throws every collision out. It needs no API key — the
dump is the free CDN one the element names already come from.

That names 540 of the 2,647 prints, but the 20% is not spread evenly: it is
nearly every print on a tile, plate or helmet and none at all on a minifig
head, torso, leg or hip, which are over half the database. LEGO issues a
printed tile its own design id and LDD files the print under it, while a
printed head's decoration id belongs to a separate series Rebrickable does not
carry. The picker says how many of a design's prints it matched, so which is
which is visible rather than guessed at.

A named print is also looked for in your own LDraw library, by the number the
part's author credits in its header (`0 !KEYWORDS Rebrickable 3070bpr0002`),
which about 9,000 of the library's 25,000 parts carry. That is an exact
identity asserted by the author, not a guess from the name, so a print marked
**in LDraw** really is the one already on disk and need not be made again: 348
of the 540. **Element photos** swaps the flat prints for photographs of the
elements, as the Builder picker shows them; prints with no matched element,
and elements neither LEGO nor Rebrickable photographs, keep the flat print.

How it is stored: `Primitives/LOD0/<design>.g` is the plain mould and `.g1`,
`.g2`... the surfaces a print goes on, each a little binary mesh (`"10GB"`,
counts, flags, positions, normals, UVs, triangles) in LDD's centimetres with
V upside down; `DecorationMapping.xml` says which print goes on which surface
of which mould, and `Decorations/<id>.png` is the print. The OBJ holds every
surface the mould has, printed or not, so importing more prints later never
rewrites it differently. A curved mould's `.g` leaves out the area its
surfaces cover, so they are folded back into the OBJ's `Shell` as well: these
OBJs are read as a whole mould with the print patches lying on it. Skipped:
the 71 flexible parts (hoses and belts,
which are bones rather than a plain mesh), prints whose PNG or whose surface
mesh LDD does not ship, and `Assemblies/` (multi-part elements such as a
torso with arms). A packed `db.lif` is not read; LDD unpacks it on first run.

## Review: a Parts Tracker part against LEGO's own

**Review** (beside Prints and Parts in the header, or start the program with
`--review`, for instance from a shortcut to `tex2ldraw.exe --review`) is for
reviewers of patterned parts on the LDraw Parts Tracker. It writes nothing:
it only shows.

The list is every patterned part of the unofficial parts on this computer
(`ldrawunf.zip`; **Update** downloads today's). Opening one reads the part and
its unofficial subfiles from library.ldraw.org as they are now, and says so when
they have changed since the download. LEGO's own part is found through the
numbers in the part's header (`0 !KEYWORDS Rebrickable 3626cpr1234`): Rebrickable's
free element list gives its elements, and the Builder app's part index their
mould and decoration, which are fetched into a cache of their own (the `review`
folder next to the settings, never the Library) and lined up with the tracker
part. With a Rebrickable key (Settings) a part that only names its BrickLink
number is found too. Where nothing is found, **Name the original by hand** takes
an element number, or a design and a decoration number. Shortcuts of several
parts (a torso with arms) are listed, but only single parts get an original.

**Print lies on** says which surface of LEGO's mould the print is laid on, with
the share of it that then falls where the tracker part is printed. A low share
is warned of. Where the print is in the wrong place, pick another surface
there: the whole part, one of the mould's print surfaces, or either on its
second layout. The choice is kept for the part.

LEGO's part is turned about its upright axis to where its print best matches the
tracker's, when its shape fits as well there. **↺ 90°** and **↻ 90°** turn it by
hand; that turn is kept for the part until **Undo turn**.

- **Side by side** and **Overlay** (with Blend to fade between the two) share
  one camera; Wireframe, Edges and the colour modes work on both.
- **Rebrickable**: name, the colours it is made in, pictures and sets, from the
  free lists and the sets with 3D instructions; with a key, every set. A
  picture opens large; **Open on Rebrickable** goes to the part's page.
- **Header**: the Rebrickable number, the BrickLink number and the sets the
  part's header names, held against Rebrickable. Without a key a set is only
  confirmed, never doubted, and the BrickLink number is not checked. A category
  that is only "Minifig", which LDraw no longer uses, is warned of.
- **Colours**: the LDraw colours of the tracker part's faces, and the colours
  LEGO's print is made of, read as Prints reads a picture (the blends along
  an edge are no colours of their own); one side's alone are marked. Below
  them, the part's own colour and the pattern's colours as Rebrickable's name
  of the part gives them.
  They are named as Rebrickable names them (Warm Tan for LDraw's 371 Medium
  Tan), and the preview colour starts as the element's own.
- **Overlaps and gaps**: faces of the part lying on each other, and slits
  between faces that should meet, over a tolerance (0.05 LDU unless changed).
  Faces of primitives are not compared with each other, and a slit whose rims
  carry edge lines is meant to be open. Clicking a finding zooms in on it and
  lists the lines of the part's files its faces come from, with **Copy**, to
  paste into a review.
- **Against LEGO's print** (off until asked for): where the part has a colour
  LEGO's print has nowhere within the tolerance (2 LDU unless changed), and the
  other way round, striped yellow and black on both views. A line a little to
  the side, or a little thinner, is not a difference.

## Checks

```
.venv\Scripts\python -m pytest -q tests
.venv\Scripts\python -m bench.official          # vs official 3069bp*.dat patterns
.venv\Scripts\python -m bench.curved --kind head # round trip on official 3626cp*/973p* fronts
```

Pipeline: resize -> k-means in Lab -> drop anti-aliasing blend colours ->
snap to LDraw colours -> 4-connected regions (diagonal pinches removed, specks
and blend slivers merged) -> boundary chains on the pixel-corner lattice ->
corner detection, smoothing, Douglas-Peucker -> constrained Delaunay per
region -> quad merging -> .dat (BFC CERTIFY CCW).

Tests of what needs `lego-bridge`, LEGO's meshes or the LDraw library are skipped where those are missing.
How the code works is in [docs/how-it-works.md](docs/how-it-works.md).

## Licence

[MIT](LICENSE). What it builds on, and whose, is in [CREDITS.md](CREDITS.md).
