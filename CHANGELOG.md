# Changes

Each release's section is its release note: the release workflow puts the section
for the version in `pyproject.toml` on the Releases page, and stops when there is none. Write it for the people
downloading the app.

## 0.37.2

Letters redrawn from a font, also where the app does not find the text itself, and settings that are easier to find in the new layout for Prints. There is no 0.37.1.

- The new layout for Prints: disc and ring primitives and **Symmetric** are under **Outlines**, no longer under File, and **More settings** is gone. Every setting of a group shows when the group is open, the rarer ones further down under headings such as *Letters* and *Faces*.
- New: **Letters…** redraws letters from a font where **Text as font letters** misses them. In Vectors, drag a box round one line of letters, press **Letters…** (under **Draw** in the new layout), type what they say and pick the font. The words you typed are listed under **Text as font letters**, where you can change or remove them. It works on upright letters in one colour. Not with **Symmetric**, nor on outlines you have edited by hand; do the letters first.
- Fixed: **Text as font letters** said **No text found** on prints with letters on a transparent background, as PIZZA on the tile 3068bpr0019. The letters were read against the hidden colour under the transparent part, which is often their own.

## 0.37.0

A preview of a new layout for Prints, and printed heads that are smooth across the print.

**Try the new layout:** tick **Try the new layout in Prints** in Settings. It is off until you do, and you can untick it at any time. Tell us what you think in an [issue](https://github.com/fhareide/tex2ldraw/issues). In it:

- The print's settings are in six groups in working order: **Part, Placement, Colours, Outlines, Touch up, File**. One is open at a time (the pin keeps one open), and each shows its main value and how many settings you changed. The rare ones are under **More settings**. **Next**, at the bottom, opens the next group in the view that suits it, and is **Save** in the last one.
- A **?** beside each setting says what it does and when to use it, some with a picture. Settings with a clearer name also tell their old one there.
- **Something looks wrong?**, at the top, lists what can be wrong with a print, such as *a colour is wrong or missing*, and shows just the settings that help.
- Your sets and parts, and the settings, can be hidden with the buttons at each end of the top bar, so the picture gets more room. In windows less than 1400 pixels wide the list opens over the picture.
- The Vectors tools are in a strip beside the picture, in seven groups. **What each tool does**, under Touch up, explains them.
- Two menus say what the view shows. **Shading** picks how the part is drawn: shaded, with edges, with conditional lines, random colours or BFC. **Overlays** turns what is drawn on top on and off, among them **Outlines on the part** in Vectors + 3D, and **Statistics**, the numbers under the 3D view.
- Editing the outlines on the part is a view of its own, **Edit in 3D**, in place of the **Vector overlay** tick. **Blend** is on the picture.
- In 3D, X, Y and Z balls in the bottom left take the place of the Front, Back, Left, Top and 3/4 buttons: click one to look from there, or drag them. The part can be turned past the top and the bottom.
- Before the first edit by hand of a print, a window tells you that it locks the settings under Outlines. Tick **Don't show this again** to go without; Settings brings it back.
- The **Parts** tab is not in the new layout. *Make the plain part*, on a print whose part LDraw lacks, opens LEGO's mesh in LDraw Part Studio (0.3.0 or later) instead.

In both layouts:

- Fixed: printed minifig heads were saved without the plain head's conditional lines under the print, so the printed side looked faceted. They now have the same lines as the plain head, and none along the print's own shapes. Save a head again to add them.
- Fixed: **Smooth** in the 3D view now works across a print on any curved part. It used to stop where the print cut the part's faces up.
- Fixed: the Vectors tools were missing in 3D with **Vector overlay** on, after a visit to Parts or Review.
- The **⋯** button on a part's picture is smaller and shows after a moment, so it is harder to click by mistake. Right-clicking a part or a project opens the same menu.

## 0.36.0

A clearer answer in Review, mirroring from one side to the other, and fixes for prints, colours and stickers reported on 0.35.0.

- The app is now written Tex2LDraw. Your settings, folders, downloads and commands keep the name they had.
- Formed stickers on LDraw's sticker backs stay on the part. On the curved slope 15068 the lower end of the sticker went into the part, and its folds did not line up with the part's ([#84](https://github.com/fhareide/tex2ldraw/issues/84)).
- Fixed: with **Symmetric: half in a subpart, mirrored** on, a head could get a second row of lines a hair beside one of its own, all the way round ([#76](https://github.com/fhareide/tex2ldraw/issues/76)).
- Fixed: a print of thin lines could be saved with no print at all on LEGO's own mesh, as the cracks and the Battle Droid face on the curved brick 6192 ([#66](https://github.com/fhareide/tex2ldraw/issues/66)). The shared base took the lines for specks. An empty base is made again when you open the part.
- Fixed: a print made for an older mesh of its part landed in the wrong places when LEGO's part index doesn't say which mesh it is for, as the dirt stains on the Stormtrooper helmet 42861 ([#67](https://github.com/fhareide/tex2ldraw/issues/67)). The app now looks at how the print lies on the mesh. **Change fit…** still lets you pick another.
- Fixed: the **Rebrickable** button opened a search for a number that doesn't exist on parts whose textures have another number than the part.
- Fixed: Review drew the print of a torso with arms and hands in the wrong place, as the front of 76382pgw on the neck ([#70](https://github.com/fhareide/tex2ldraw/issues/70)). LEGO's torso was lined up with the middle of the whole part, hands and all.
- Fixed: small extra bits of colour where an outline comes close to the edge of its texture, as the black feet on the corners of the tile 87079pr0156 ([#87](https://github.com/fhareide/tex2ldraw/issues/87)).
- Fixed: prints on the 2 x 2 tile with a rounded end, 5520, came out a quarter turn off, as LEGO's model of it faces another way than LDraw's ([#83](https://github.com/fhareide/tex2ldraw/issues/83)). Open the print again and leave out any turning you did by hand. Parts are lined up again the first time you open them, which can take a moment.
- **Mirror ⇠** and **Mirror ⇢** in Vectors copy to the other side of the part: select one eye, and the other becomes its mirror image, or is made where there is none ([#72](https://github.com/fhareide/tex2ldraw/issues/72)). Before, one eye on its own was mirrored in itself; Shift-click still does that.
- A print LDraw may already have under another number is pointed out, with a dashed mark such as **LDraw 27152p01?**, as the lobster 27152pr0002 ([#82](https://github.com/fhareide/tex2ldraw/issues/82)). LDraw's file has the same BrickLink number, but was made for another Rebrickable print, so compare the two before you make it. A file that names only the BrickLink number now counts as in LDraw. This needs a Rebrickable key.
- Fixed: LEGO's silver and dark titanium inks were given the colours **Flat Silver** and **Titanium Metallic**, which no official LDraw print uses. They are now **Metallic Silver** and **Metallic Dark Grey**, as LDraw's own prints have them ([#71](https://github.com/fhareide/tex2ldraw/issues/71)). You can still pick the other two by hand. A colour you chose yourself is kept; a part you open again gets the new ones where the app chose.
- Fixed: the eyedropper could name another colour than the app gives the same spot, as Titanium Metallic for LEGO's black.
- Fixed: LEGO's yellowish green was always read as **Light Lime**, in Prints and in Review. It is now **Yellowish Green** ([#89](https://github.com/fhareide/tex2ldraw/issues/89)). Light Lime can still be picked by hand.
- Fixed: LEGO's part sat a little off the LDraw part for some bricks and slopes, as the brick 3622 in Review's **Overlay**, 1.25 LDU too low ([#88](https://github.com/fhareide/tex2ldraw/issues/88)). The same goes for the corner brick 2357 and the slopes 3297, 3298, 15068 and 88930, in Review and in Prints. Parts are lined up again the first time you open them, which takes a little longer that once.
- Review's **Summary** is a traffic light: **Go**, **Have a look** or **No-go** ([#80](https://github.com/fhareide/tex2ldraw/issues/80)). Each check has a light of its own, and the worst one sets the answer. What could not be checked is never a Go, so a part without LEGO's own part to compare with is always worth a look. It is a hint only; **What sets the colour** in the Summary has the rules. The window that shows it when a part is opened has a **Don't show this again** tick.

## 0.35.0

A clearer left panel, and fixes for the first issues reported on 0.34.0.

**Updating from 0.34.0 or older:**

- **Update now** and **Download** in those versions can't fetch this one, as the project has moved to a new address. Download it from this page once; later updates work from the app again.
- Parts you saved in the default folder, `Documents/tex2ldraw`, move to `Documents/tex2ldraw/Single parts` at the first start. If another program, such as LDraw Part Studio, reads parts from the old folder, point it at the new one.

- New: the left panel starts with a home page. **Single parts** is always at the top, with every set you added as a card below it. A set's page shows its parts as pictures: missing, saved by you, and in LDraw already. Your projects are cards there too; their folders are unchanged.
- New: **+ Add set** finds a set, ticks the printed parts LDraw lacks and adds it, with no project to make first. No part opens until you pick one. Its parts and its stickers are always both shown. **+ Add part** adds one part to Single parts. Photos, your own images and Lego Digital Designer are in the same window.
- New: **⋯ > Remove from list** takes a set or part you are done with off the list, with **Undo**. No file is deleted, and adding it again brings its settings back.
- New: single parts and projects each have a folder of their own, `Single parts` and `projects` in `Documents/tex2ldraw`. Settings can change both; a folder you chose before is kept for single parts.
- New: a search over everything on your list.
- New: work from earlier versions is found at the first start: your projects, and the parts you saved without one, which go under Single parts. Parts saved in the old default folder, `Documents/tex2ldraw`, move to the `Single parts` folder in it; nothing else is moved. **⋯ > Find earlier work…** looks in another folder.
- New: every part you save keeps its settings. One opened from All textures goes on the Single parts list when saved, and opens with its settings the next time.
- Fixed: one sticker in a project turned off the shared bases of all its parts.
- Fixed: pinned points moved when you dragged the line they are on (#73). They now stay put when you drag, Move, Rotate, Scale or Align; unpin them, or type a place in **Position**, to move them.
- Fixed: strips of a print were missing when two of a mould's prints cover the same place, as on the half-round wall 24593 (#85). Such parts are fitted again when you open them.
- Fixed: every print of a mould LDraw lacks could be saved with 0 faces, as on the wolf 6329 (#77). One print with a colour filling the space around its texture areas left the shared base empty. An empty base is made again when you open a print of the mould; prints already saved with no faces need saving again.
- Fixed: a print could land in the wrong places when LEGO had since given the mould's mesh a new texture layout, as on the Mandalorian helmet 87610. Each print now goes on the mesh revision it was made for, with a shared base and files of its own (`87610-revl.dat`). Parts already saved from such prints need saving again.
- New: **Mesh revision** under **Change fit…** puts a print on another revision of the mesh, if the automatic choice is wrong.

Review:

- Fixed: a print is compared on the mesh revision it was made for.
- New: **↺ 90°** and **↻ 90°** turn LEGO's part when it does not stand as the tracker part does (#86). The print is compared again and the turn is kept for the part; **Undo turn** goes back.
- Fixed: a tile printed nearly all over could be shown half a turn off (#86). LEGO's part is now turned there too.
- New: a warning when a part's category is only "Minifig", which LDraw no longer uses, with the category its title suggests (#81).
- Fixed: the search finds a part by its file name, with `.dat` (#79).

## 0.34.0

Prints from photos.

- New: **+ Add parts > From a photo of a part** makes a print from a photo. Drag four corners onto the printed face and the photo is straightened. It works for tiles, bricks, panels, slopes, signs and other parts with one flat printed face, and the print goes on the real part.
- New: **Minifig heads** from photos. The head is found in the photo and its face unrolled; sliders put it right when it is off. One photo rarely shows the whole front, so you can add up to 12 from different sides and they are combined into one face. Only the front of the head is made.
- New: Paste a Rebrickable link or part number to get the picture, the part and its keywords, and to see if LDraw already has the print. This needs your Rebrickable key. Pick between its pictures, each marked as a photo, LEGO's own or an LDraw render. Buttons open the part's Rebrickable, BrickLink and BrickOwl pages, where you can copy more photos to paste in.
- New: A blurry photo can be redrawn by Google's Nano Banana, either by hand in the Gemini app, with the picture and prompt ready to copy, or from tex2ldraw with your own Gemini API key, at Google's price. Check the result against the photo, as it can change details.
- New: **16** beside a colour in the colour list makes it the part's own colour.
- macOS: the app has a new signature. If macOS asks about your saved Rebrickable key after the update, choose **Always Allow**.

## 0.33.0

A bridge to LDraw Part Studio, the LDraw part editor by the same author.

- New: **Open in LDraw Part Studio** after Save. The part opens as a new tab in the Part Studio window already open, which comes to the front, or Part Studio starts with it. When Part Studio is not on this computer, tex2ldraw offers to download the latest release from GitHub, checked against GitHub's checksum.
- New: **File > Make a print in tex2ldraw** in Part Studio (0.3.0 and later) opens tex2ldraw's Library searched for the part's number, and brings tex2ldraw to the front. Part Studio starts tex2ldraw when it isn't running, and downloads it when it isn't on the computer.

## 0.32.0

Stickers of your own.

- New: **Sticker of your own (outline from the image)** in the Part list makes a flat sticker from any image, for stickers LEGO never made or for printing your own. The outline is either the print with a margin round it, in LDU, or a cut line drawn in one colour, which is not printed: the sticker's edge runs along its middle. The sticker is 0.25 or 0.5 LDU thick and its size comes from the image's DPI. The margin is colour 16, so you can make it white or clear in the colour list. A 0.25 LDU sticker uses LDraw's sticker back when one has the same shape. Outlines are smoothed into straight lines and even curves, not traced pixel by pixel.

## 0.31.4

Fixes for updating in place on macOS.

- Fixed: after **Update now** on macOS the app could go on being called "tex2ldraw.app.new". The new version is now unpacked under the app's own name, and a start deletes what an earlier update left beside it.
- Fixed: after an update on macOS, the Keychain asked for your login password before tex2ldraw could read its Rebrickable key. The macOS app is now signed with the same certificate in every version, so once you choose **Always Allow** later versions are trusted too. This update still asks once, as its signature is new. macOS still calls tex2ldraw an app from an unidentified developer.

## 0.31.3

Fixes for two issues reported on 0.31.2.

- Fixed: **Review** showed a round part's print half a turn away from the tracker's (#64). A round part like a dish fits the tracker's shape at any turn, so the turn the fit happened to keep decided where the print landed. Review now turns such a part about its axis to where its print best matches the tracker's, and says so under LEGO's part.
- Fixed: T-junctions after moving part of a print (#65). On a Friends head with its mouth moved, the back of the head went into the file as a reference to its library subfile, while the face beside it was cut into finer triangles, leaving open seams along the edge between them. The subfile now goes into the file as triangles when it borders cut print triangles.

## 0.31.2

Update in place, missing textures fetched again, and parts LDraw lacks easier to reach.

- New: **Update now** puts the new version in place of the app and starts it. The download is checked against the size and checksum GitHub gives for it; the old version is moved aside and deleted at the next start. Where the app cannot change itself (run from Python, a folder it cannot write to, a macOS app not in Applications) the dialog says why and keeps the download link.
- New: a project with textures missing offers **Download again**, for every part at once under the project's count, on each part, and in the message when you open one. The folders are read again first, then the prints are fetched again from the LEGO Builder app by their decoration and the stickers with their sheet.
- New: a print on a part LDraw lacks says so on its **Autoconverted** badge, with a link to make the plain part in **Parts**. Going to Parts from such a print opens its mould there and builds it.
- Fixed: prints whose mould had come from your own Original geom folder, which 0.31.0 no longer reads, showed as unsupported. The mould is now fetched from the LEGO Builder app when you open the print.
- Fixed: the **Original model** view showed a multi-colour part in one colour. Each colour region (a cap, the hair) now has its own colour, as in the LDraw view.

## 0.31.1

Fixes for the issues reported on 0.30 and 0.31, and more in Review.

Prints:

- Fixed: **Parts** failed with "No OBJ for … in the original geom folder" on parts whose mesh had come from your own Original geom folder, which 0.31.0 no longer reads. The mesh is now fetched from the LEGO Builder app when you open the part.
- Fixed: quads in the file with **Merge triangles into quads** off (#55). On curved parts the corner clean-up joined them whatever the switch said.
- Fixed: print triangles lying across a conditional line of the part (#56). Where a part turns gently, two of its faces are nearly in one plane, and the clean-up folded a corner or joined a quad across the edge between them. A face now stays on one flat stretch of the part.
- New: **Change fit…** for custom parts (#53): pick the LDraw part the print is cut into, or replace the mesh. The part keeps its name.

Stickers:

- A sticker's title has the size of the LDraw back under it (#57): a sticker 3.7 studs long on `stickerback018x038` is "Sticker  1.8 x  3.8".
- A shortcut's title keeps LDraw's spacing, "Tile  2 x  4 with Sticker" (#58); so does the default title of a patterned part.
- A flat sticker within 1 LDU of the middle of the face it lies on is put in the middle (#58), where LEGO's instructions have it a fraction off.

Review:

- New: **Summary** (#61): what the checks found, in a box at the top and in a window when a part is opened (a checkbox turns the window off). Click a line to go to it.
- New: **Read again** (#62) reads the part and its subfiles from the Parts Tracker now, after you have submitted a correction. The note says how long ago the part was read.
- New: **Triangles that make quads** (#63): pairs of triangles in the part's own files that could be one quad, file by file, with **Copy pairs** and **Copy file**.
- A thin line that is missing, or drawn somewhere else, now counts as a difference from LEGO's print (#60). The check looked at how wide a differing area was, so a line narrower than the tolerance passed wherever it lay.
- Differences are shown in their own colours with the rest of the part greyed, in place of the yellow and black stripes, and are no longer hidden in places on the tracker part.
- The print is compared every time a part is opened; the checkbox only turns the marks on.

## 0.31.0

Prints that cover a rounded part, prints laid on the wrong part of LEGO's mesh, and prints cut off by the LDraw part:

- New layout: **Patches**, beside Texture UVs and Unrolled. The part is cut where it turns and each patch is seen straight on, so a print that covers a whole rounded part (a wig painted all over) lies in a few large flat pieces. **Fewer patches** sets how far a patch may turn: fewer and larger, each squeezed a little more at its rim. Colours that run into each other come out as bands; Colours sets how many.
- Fixed: a print laid on the wrong part of a head (releases issues #59 and #60: the Animal Crossing head 105708 and the head 112519 of set 10352). LEGO's mesh can carry two texture layouts, and each piece of a part (face, hair, hat) may use its own. The app now picks per piece, by whether the print runs on across the texture's seams. Review's **Print lies on** has the same choice, "each piece on the layout its print fits".
- Fixed: single faces left in the part's colour inside a print (a wig's locks, where LDraw's mesh cuts across a crease LEGO's follows). Such a face now takes the print when the faces round it do. Every fitted part is fitted again the first time it is opened.
- New: a warning under the fit when **print is cut off** by the LDraw part's own subfiles "without Patternable Area", with how much and in which subfile. **Show on the part** marks the faces in red in 3D. **Write adapted base part…** writes those subfiles again, the faces the print reaches moved to the patternable subfile beside them, into a folder of their own in the output folder: files for the Parts Tracker. Your library is not changed.
- Changed: the **Original textures** and **Original geom** folders are gone from Settings and no longer read. Prints and LEGO's meshes are the ones the app fetched or imported itself, so a part is never fitted from an older mesh of the same number kept elsewhere. Prints and meshes that were only in those folders are no longer listed: fetch them with **+ Add parts**, or drop PNGs on the page.

Vectors:

- **Fill colours**: a switch that fills every area with the colour it will get, so areas are easy to tell apart.
- **Colour** takes several areas at once: Ctrl+click areas, or drag a box over the part in 3D, then click one of them and pick a colour. Lines between areas that end up the same colour are removed.
- **Shift+Delete** removes the lines whose points are all selected (or the selected lines) and joins the areas on either side; Delete alone still removes only points. **Remove line** does the same from the toolbar.
- On a Patches layout, removing a line at a patch's rim keeps the area's colour instead of joining it to the part's colour.

Also: the app has its own icon, in the window, the taskbar and the browser tab.

## 0.30.2

Review, where LEGO's print lies:

- Fixed: a print laid over the whole of LEGO's part instead of on its own surface (the dish 2654 with a Dark Pink oval had the pink across its top). LEGO names such a print and its surface a little differently, and the two were not paired.
- The surface is now also checked against the tracker part: the one whose print falls where the tracker part is printed wins, where one does so clearly better.
- New: **Print lies on**, under LEGO's part. It names the surface the print is laid on and the share of it that falls where the tracker part is printed, warns when that share is low, and lets you pick another surface. Your choice is kept for the part.

## 0.30.1

Review, the colours:

- **LEGO's print** is read the way Prints reads a picture, so it lists the colours the print is made of. It used to give every pixel its nearest LDraw colour, and the blends along each edge showed up as greys and silvers of their own: a pig's black and white eyes came out as ten colours.
- **Named by Rebrickable**, a new list under them: the part's own colour, and the pattern's colours as Rebrickable's name of the part gives them ("... with Black Eyes and White Pupils Print"), each ticked when the tracker part has a face of it.

## 0.30.0

New: **Review**, a third mode beside Prints and Parts, for checking a patterned part on the LDraw Parts Tracker against LEGO's own part. This is a first version, to try out. Start the app in it with `--review`.

- **The list** has every patterned part of the unofficial parts on your computer (Update downloads today's), with a picture, a search and a filter for the parts whose LEGO part is found.
- **Opening a part** reads its file from the Parts Tracker as it is now, and says which of its files changed since your download.
- **LEGO's part** is found through the Rebrickable number in the part's header and fetched from the LEGO Builder app, into a cache of its own (not your Library). It works for single parts in sets with 3D instructions; shortcuts of several parts are listed but not compared yet. The original can also be named by hand, as an element or a mould and decoration.
- **The views**: the tracker part and LEGO's side by side, turning together, or one over the other with a Blend slider; with wireframe. The preview colour starts as the colour Rebrickable gives the element, and a mould of several colours has each in its own.
- **Rebrickable**: the part's name, colours, pictures and sets (every set, and Rebrickable's picture, with a Rebrickable key). A picture opens large; buttons open the part's pages on the Parts Tracker, Rebrickable and BrickLink.
- **Header**: the Rebrickable number, BrickLink number and sets in the part's header, held against Rebrickable.
- **Colours** of each side, named as Rebrickable names them.
- **Overlaps and gaps** among the part's faces, marked on the part. Anything under 0.05 LDU is left alone, and a slider sets that. Clicking a finding zooms in on it and lists the lines of the file its faces come from, to copy into a review.
- **Against LEGO's print**: where the part's colours differ from LEGO's print, striped on both parts. Off until asked for, and differences under 2 LDU are left alone; a slider sets that too.

Nothing is posted to the Parts Tracker: Review only reads.

## 0.29.4

New: **Room past the print** for the Unrolled layout (under Layout, in LDU; 20 is one stud). At 0 each unrolled piece ends just past the print, as before, so an outline moved beyond it had nothing to lie on: a band dragged further up a leg lost its colour bit by bit. Raise the number and each piece takes in that much of the part round its print, so outlines can be moved or drawn where LEGO printed nothing. Two printed areas stay two pieces, and a piece does not go round a sharp edge of the part. Vector edits already made stay where they are on the part when the number changes.

## 0.29.3

Changed: with **Upscale** on, a part's texture (TEXMAP) is the upscaled print, the one the views show and the faces are made from, with its Sharpen and Flatten. It was always the texture at its own size: a sticker's 256 x 128 picture is now 1024 x 512 with Upscale Fast. It lies on the part as before. With Upscale off nothing changes.

## 0.29.2

Fixed: stickers on Technic parts sit on their part. LDraw has many of those parts (beams, panels, the changeover catch 89679) lying along another axis than LEGO has them, and the part was lined up the wrong way round: the sticker stuck out through the part or lay several LDU off it. On the sheets of sets 42235 and 42242 about 25 stickers missed; all that are placed are now on their part. Stickers on 32526, 11946 and 11947, which were not placed at all, are placed too. A part that fits LDraw's in no position is still left without its stickers (2457, 24309).

## 0.29.1

Fixed: a small printed detail in a colour of its own is no longer lost on a large print. A colour with under 0.05% of the print was dropped as noise and its pixels given to the colour beside it, so the detail got no outline: the dog's red tongue on the minidoll torso of set 42693, 84 pixels of a 512 pixel texture. Such a colour is now kept when it fills an area of its own; scattered stray pixels are still dropped. A print with a detail like that has one colour more than before.

## 0.29.0

New: **Texture (TEXMAP)** also for a print on the flat faces of a fitted part (a tile fitted to its LDraw part, a slope's top, a part's flat sides) and for bent stickers. A bent sticker gets the picture on each flat stretch of its part: 39 on the windscreen sticker of set 77262, all using the flat sticker's picture. Prints that follow a curve (heads, round bricks) and multi-colour moulds still have none.

Changed: the 3D view shows the faces and the texture of such a part at the same time. **Print as: Faces | Split | Texture** replaces the Faces - Texture slider. Split draws the faces left of a line and the texture right of it; drag the line. Text in the view says which is which, and in Faces or Texture that the file holds the other too.

Changed: in the 3D view, the folded Part tab says **some hidden** when a part of what is open is switched off there, and names it. A part's body switched off earlier stayed hidden for every part opened after, with nothing to show why.

Fixed: a print that was laid out **Unrolled** by itself goes back to its own layout when the unrolled one does not hold the print, such as a minidoll head whose face came out in shards. A layout you chose yourself, cut or edited stays.

Fixed: "is not a sticker of a fetched sheet" when opening a sticker whose picture is also among your own images under the same file name, for example imported for a custom part. The sticker is read from its sheet again. A custom part that uses an image of that name now gets the sheet's picture too.

Changed: the Builder picker shows **Parts and stickers** by default; it was No stickers, so a set's sticker sheets were not listed. If you have changed any of its filters before, yours are kept: switch that one yourself or reset the filters.

## 0.28.0

New: **Texture (TEXMAP) with the faces as fallback**, a setting beside Conditional lines, for flat prints and flat stickers. The part is saved with the print as a picture too, in a `textures` folder beside it. A program that shows LDraw textures draws the picture; any other draws the faces as before. Off by default. Curved parts and bent stickers are not covered yet, nor a print with Symmetric on.

New: with that setting on, the 3D view has a **Faces - Texture** slider: the texture at one end, the faces at the other, both blended in between.

## 0.27.4

Fixed: a flat sticker shown on its part, and in the part's shortcut, lies on the LDraw part's face. LEGO's slopes are a degree or two off LDraw's, and the sticker stood off the face at one end (nearly 1 LDU on 5404).

Changed: a bent sticker's file has fewer faces. Its underside, which is never seen, is as few triangles as stay within 0.1 LDU of the part, and a corner with one colour all round it goes when the form moves less than 0.05 LDU. The windscreen sticker of set 77262 is 1,119 faces, down from 1,420.

## 0.27.3

Fixed: a bent sticker that has no LDraw sticker part of its own is laid on the LDraw part's facets and cut only where that part folds. It was cut along LEGO's own mesh, into hundreds of small pieces, and along the edge between the two colours of a dual mould part. On the windscreen sticker of set 77262 the print is in 41 flat pieces, not 361. The number of faces falls less (about a tenth there): every fold of a curved part still has to cut the print. Lower Detail or fewer Colours for fewer faces.

## 0.27.2

New: **Upscale** has two settings, shown under it when it is on. **Sharpen** (Fast) is how much the enlarged print is sharpened. **Flatten** (Fast and Learned) is how strongly its colours are merged into even areas before they are reduced; 0 leaves them as they come. Changing Flatten with Learned is quick: the slow part is kept.

Fixed: with Upscale on, the views show the print at once and switch to the upscaled one when it is ready. With Learned the picture was missing for a minute or more, or for good on a print too large for it.

## 0.27.1

Fixed: a print no longer opens in the **Unrolled** layout by itself when that layout can't hold it. Minidoll heads and torsos came out in shards or as one flat colour (issue #51). The switch now only happens when the unrolled layout holds the whole print; Texture UVs is used otherwise.

Fixed: a sticker LEGO bends onto a part (a windscreen) is no longer partly under the part's surface. It now follows the LDraw part, which can be shaped a little differently from LEGO's.

Fixed: a formed sticker's file is cleaned up like a curved part's when it is saved: no T-junctions, twisted or inward quads, or faces without area. Saved parts no longer end with an empty line.

Fixed: a sticker on a part that is the same front and back but for one wall (a panel) was placed on the wrong side. The same fit is used for prints on such parts.

Changed: the neck peg of a minidoll torso (1006030) never takes print, whatever LEGO's texture has in its hole or at its foot. The torso is fitted again the first time it is opened.

## 0.27.0

New: **Layout: Unrolled** for prints on a part's own mesh. Each printed area of the part is laid out in one flat piece, instead of the many small pieces LEGO's texture has it in, so outlines don't break at the seams and points don't jump in 3D. Draw your own cuts on the part in 3D. A print spread over many more texture pieces than it has areas on the part opens in this layout by itself; choosing Texture UVs switches back and stays.

New: **Follow mesh** (N) in the vector editor. A line switched to it cuts none of the part's triangles: the colours meet along the part's own edges, and triangles left in one colour are saved as the part's own triangles. Select a whole line, or two or more points on it for just the stretch between them. N again switches it off.

New: **Find mesh lines** selects the stretches of the lines that run along a crease of the part (where it bends at least the angle beside the button, like where a sole meets a boot), ready for Follow mesh.

New: **Mirror print** for prints that are the same on both sides of a part, like a pair of boots. Select something on the side to keep and press it: that side's print is saved once and drawn again mirrored on the other side, so the two stay the same as you go on editing. In the Unrolled layout the other side shows as a copy of the kept side, picture and lines; it is not edited and follows what you do and select on the kept side.

New: **Upscale** is now a choice: Off, Fast (a sharp resize, under a second) or Learned (the earlier upscaler, slow). The views show the upscaled print.

Changed: a click on a line in the vector editor selects the segment under it, not the whole line. Ctrl/Cmd-click adds a segment or takes one out; a click on the only selected segment selects the whole line.

## 0.26.0

New: edit the vectors on the part in 3D. Turn on **Vector overlay** in the 3D view and every Vectors tool, key and mouse action works on the part itself: drag points over the surface, click lines, box-select, double-click to add a point, Draw, Move/Rotate/Scale, Bevel and the rest. Alt-drag turns the part, Shift- or right-drag pans.

New: **Vectors + 3D** shows the flat Vectors editor beside the part with its vector overlay; an edit in either shows in both.

New: the vector overlay lies exactly on the part's surface at any angle, and **Lines** turns its lines off to show only the points.

New: Colour an area (O) lists the print's own colours first, so you can move one area into another colour of the print.

Faster: a convert after a vector edit takes about 1 s instead of 18 s, the 3D preview about 3 s instead of 9 s, and opening a print is quicker.

## 0.25.5

Fixed: on a minifig head, Mirror in the vector editor gave the two halves of a mouth cut by a line along the middle different numbers of points (issue #47). On a curved part it mirrored around the middle of the selection, not the head's middle (X 0), so the halves didn't line up. It now finds X 0 on the head itself.

New: Shift-click Mirror to mirror across the middle of the selection instead of the part's middle (X 0).

Fixed: Position (P) didn't open for points on a head's rounded chin, such as the lower junctions on a line along the middle (issue #45). It only worked on the flat band of the head. It now works anywhere on a curved part, using the facet each point is on.

## 0.25.4

Fixed: patches of the plain colour at the back of shoes and legs (issue #48). Where a part's texture wraps round and meets itself along a seam (a shoe's heel), pieces across the seam took their texture from both ends and were left unprinted. They now take the texture at their centre. Fitted parts are fitted again when you open them.

Fixed: in the vector editor, Dissolve (X) skipped the point where a closed outline starts (issue #44).

## 0.25.3

Fixed: prints missing in places since 0.23.4 (issue #48). On legs and shoes, the inner sides were left unprinted as if they were the inside of a hollow part; that now only happens to faces looking straight into a hollow (a mushroom's underside). Where a print crosses a seam in LEGO's texture map (the poodle's chest), points were moved across the seam and the print beside it shrank. Fitted parts are fitted again when you open them.

Fixed: on a head and other round parts, saving with **Clean up corners at the part's edges** pulled print corners onto the lines where the round surface's facets meet, cutting shapes straight and blunting tips (issue #46). The full Clean-up reach now only applies where the facets meet at a crease (30° or more); on gentler lines a corner moves at most 0.05 LDU.

Fixed: a tile's print didn't open (issue #49).

Vector editor:

- **Mirror** works on a shape the line along the middle cuts in two: each line on the other side becomes the exact mirror of its counterpart (issue #47).
- **Mirror** flips around the part's middle (X = 0) where the selection spans it, so mirrored points read exactly ±X, and the Position box rounds both signs alike (issue #45).
- **Mirror** takes pins along to the other side (issue #45).
- The **Position** box has a **Pin** checkbox (issue #45).

## 0.25.2

New: **Pin** (key **F**) in the vector editor, to fix points in place (issue #45). Select points and press F to pin them; they get a red ring, and F again unpins them. Pins are kept with the vector edits and move with their points.

- **Circle** keeps the pins and puts the curve through them: through 1 to 3 pins a circle, through 4 an ellipse square to the picture, so pins at the top, bottom, left and right make a stretched circle; past 4 the ellipse that fits them best. The other points are spread evenly round the curve between the pins.
- **Space** spreads the points evenly between each pair of pins.
- **Relax** leaves pinned points where they are.

Without pins, the three tools work as before.

Fixed: in the vector editor, the point where a closed outline starts could not be deleted (issue #44). It looks like any other point (a white dot), but Delete left it in place. It now goes like the others, and the outline starts at the next point instead. Junction points (yellow), where lines meet, still can't be deleted; move them instead.

## 0.25.0

Fixed: parts LDraw doesn't have, built from LEGO's own mesh, now get their edge lines (issue #43). Their subparts used to have no type 2 lines. Edge and conditional lines are added by the angle between the faces at each edge, the way Philo's Edger2 adds them, and each subpart gets the lines along its own faces. Printed parts split into subparts, and printed areas drawn mirrored, get the same.

New: a **Parts** mode, next to **Prints** at the top, to make a plain LDraw part from LEGO's mesh of a part LDraw doesn't have. It lists the parts from the Library that LDraw lacks, including those added from a set, and you can search for any other mould. For each part:

- **Clean up**: merge corners closer than a set distance, and reduce the mesh while the surface moves no more than a set distance. Open edges, borders between colours and sharp edges stay where they are. Flat pairs of triangles are joined into quads.
- **Edge lines**: set the angles for conditional and edge lines, as with Edger2's settings, and choose whether open edges get edge lines.
- **Edit by hand**: pick corners, edges and faces in the 3D view. Move or merge corners, put an edge line on any edge or take it off, flip a diagonal, or delete a face. Edits are kept per part and are made again when you change the clean-up settings.
- **Check**: counts open edges, edges with three or more faces, T-junctions, and corners closer than 0.05 LDU.
- **Compare**: the cleaned-up part next to LEGO's mesh as it is, or over it, with one camera for both.
- **Save**: one part with a subpart per colour region, or everything in one file.

## 0.24.1

New: a **Clean-up reach** slider under **Clean up corners at the part's edges** in the save options (issue #42). It sets how far (from 0.02 to 0.5 LDU) a print corner may move onto the part's edge or corner beside it; 0.25 LDU as before. Lower it if thin lines along the part's edges come out jagged. At 0.02 only corners a hair apart are merged, which still clears the points too close together to spot by hand. Each part keeps its own setting.

## 0.24.0

New: the app can tell you when a newer version is out. Turn on **Check for updates when the app starts** under **Settings → Updates**, or press **Check now** there. When there is one, an **Update to v…** button shows next to the version number, and a message (once per version) has the release notes and a **Download** button for your system's file. The download opens in your browser: close tex2ldraw and run the new version in its place; your settings, projects and parts stay as they are. The check only asks GitHub for the latest release and is off until you turn it on.

## 0.23.8

Changed: a subpart of the LDraw part that ends up with no print on it is written as the subpart again, instead of having its triangles copied into the file. The mushroom top 86500 keeps `s\86500s02.dat` (the dome without its outer surface) as LDraw's own patterned 86500 parts do, and only the outer surface carries the print. The Friends legs 1022657, the bird 41835 and others keep more of their subparts too.

Fixed: faces turned into a part's own hollow no longer take print. LEGO's meshes map the print onto the inside of some parts too (the inside of the mushroom top, inside the Friends legs), which put stray print where nobody can see it. Parts already fitted are fitted again.

Changed: a print corner close to a bare edge of the part, with no corner of the part nearby, is moved onto that edge, so no thin sliver is left between the print and the edge.

New: **Clean up corners at the part's edges** in the save options. Turn it off to write the faces exactly as the print was cut, without merging corners onto the part's edges or joining triangles into quads.

## 0.23.7

Changed: a print corner lying just off one of the part's own edges or corners is merged into the corner on it (issues #40 and #41). A print outline passing within a quarter of an LDU of the part's edge used to leave two points a hair apart there, with a thin sliver between them. Only corners next to the part's edges and corners move, by less than 0.25 LDU, so the print keeps its shape; corners closer than 0.02 LDU anywhere become one.

Changed: pairs of triangles that make a flat, convex quad of one colour are written as one quad. The mushroom top 86500 goes from 3,313 to 2,752 lines.

## 0.23.6

Changed: prints on curved parts are written with far fewer points (issue #39). A printed area on a flat triangle of the part is no longer cut into 3 LDU pieces, and a point with the same colour all round it is left out wherever that keeps the part's shape: inside a flat area, or on a straight fold. The points left are the part's own corners and those on the edges of the print's colours. The mushroom top 86500 goes from 5,059 to 4,019 triangles. Parts already fitted are fitted again.

Fixed: fewer small gaps (T-junctions) where printed pieces meet, and corners less than 0.006 LDU apart are joined into one.

## 0.23.5

Fixed: prints could not be fitted to many LDraw parts, failing with "could not be fitted (TypeError: unhashable type: 'list')" and built from the original geometry instead, whether the part was found automatically or chosen with **Change fit…**. This came in with 0.23.4 and hit any LDraw part with shapes ahead of a subpart, such as the Friends torso 1006030 and legs 1022657. Parts already fitted that way are fitted again.

Fixed: for parts LEGO files under a different design number (the mushroom top 35319 is 11206842), the LDraw part Rebrickable lists for the part's own number is now found and tried first: 35319 now goes on 86500.dat by itself.

## 0.23.4

Changed: printed minifig legs (3816c, 3817c) use LDraw's own leg subparts instead of copying their triangles and quads into the file. A leg printed on the front and side has `s\3817cs02.dat` (the leg without front and side surfaces); with a plain side it has `s\3817cs01.dat` (without front surfaces), as LDraw's own leg does.

## 0.23.3

New: **Legs** and **Minifig** in the 3D view now fill the other parts with the same print by themselves: open one leg of a print and its hips and other leg show with their prints too (the parts that share its decoration number). They come from your project when it has them, else from the Library, so this works without a project open as well. A part you pick by hand for a print stays picked; a print with no texture for a part leaves it plain.

New: **Head type** for minifig heads: 3626a (solid stud), 3626b (blocked hollow stud), 3626c (hollow stud) or 28621 (vented stud). The print goes on that type's own subpart in LDraw, and the file is named after it (`28621p….dat`). The type comes from Rebrickable's number for the print when the app knows it, else 3626c. A print on the front only uses the subpart with the back of the head, or LDraw's half back face (`sò6bs04.dat`).

Changed: the plain areas round a head's print are written with primitives that are only mirrored or turned by quarters, as LDraw's own heads have them: `1-4cyli`, `1-8cyli`, `1-16cyli` and the `t04o6250`, `t08o6250`, `t16o6250` tori. A plain strip no such primitive fits stays part of the print.

Changed: **Conditional lines on curved prints** is now off by default. LDraw's printed parts have only the conditional lines of the plain part under the print. Parts you saved with it on keep it.

## 0.23.2

New: **right-click a folder or file in Settings** (the LDraw library, unofficial parts, textures, geom, LDD database, the .dat folder, and where the settings are saved) to copy its path or show it in Explorer or Finder. Copying a part's numbers from the Builder picker's right-click menu now also works where the app window refused it.

Changed: **Download latest** for unofficial parts no longer changes the unofficial parts path you set. It saves ldrawunf.zip to the app's own folder, replacing the last download so only one copy is kept, and searches it after your own unofficial parts. Settings now says this under the button.

Fixed: printed **minifig hips** now use LDraw's own hips without the decorated surface (`s815bs01.dat`) for everything but the print, as LDraw's printed hips do, instead of copying in its studs and shapes.

## 0.23.1

Fixed: a part that has just come to LDraw now gets its **In LDraw** mark in the Builder picker the next time you open its set. Opening a set asks Rebrickable again about every part in it, instead of going by an answer kept for up to a month.

## 0.23.0

Sets:
- **Whole sets as LDraw models** (developer feature: from source only, left out of the packaged app): `tex2ldraw-set-model 60423` (or `python -m tex2ldraw.set_model`) rebuilds any set with 3D instructions in the LEGO Builder app as an MPD with its building steps and one submodel per sub-build, or as one flat LDR (`--ldr`). Parts are placed with the LDD-to-LDraw tables BrickLink Studio and LDD install; every placement they give is checked against the app's own geometry and corrected where it is off, and new moulds they don't know are lined up against it. Prints LDraw lacks and the set's stickers (formed over curved parts where LEGO bends them) are made by tex2ldraw and go into the MPD. Pneumatic cylinders, pumps and valves are written as LDraw's assemblies fitted to the model, with each piston slid out as far as the model has it. Pneumatic tubes follow their bends, and shock absorber springs fit between their ends. Parts LDraw has no part for are made from the app's own mesh (`--no-moulds` leaves them out). The report lists what isn't exact: those made parts, and prints or stickers that couldn't be made. In the app: **Save as LDraw model** on a set in the Builder picker.

Builder app:
- **Instructions (PDF)** next to a set's name in the Builder picker: each booklet of the set's building instructions with its size, opened in your browser, and LEGO's instructions page for the set. The booklets are the ones LEGO's page shows for your country.
- **Right-click a part** in the Builder picker to open it on Rebrickable, BrickLink, Brickset, LEGO's Pick a Brick or LDraw's Parts Tracker (its LDraw file when your library has it, else a search for the design), or to copy its element id, design id, RB part id or LDraw part.

Vectors:
- **Move** (G), **Rotate** (R) and **Scale** (S), like Blender's: the selected points and lines follow the mouse. X or Y keeps it to across or down, Ctrl snaps (whole px, 5°, 0.1), or type the amount (Scale, X, -1 flips). Click or Enter applies; Esc or a right click puts it back. Rotate and Scale go round the selection's middle as it shows on the part.
- **Duplicate** (Shift+D): copies the selected areas and moves the copy with the mouse; click to put it down inside an area, clear of other lines. The copy keeps the colour of what it copies, and an area moved whole keeps its colour too.
- **Keys…**: see and change every key of the Vectors tools. Your keys are kept in this browser; **All to defaults** puts them back.
- **Straighten** is now T and **Relax** is W, to free S and R for Scale and Rotate.
- **Rectangle** (Q): the selected points go onto the smallest rectangle round them, square to the picture when it is within a few degrees of that, and as it shows on the part (like Circle). The point nearest each corner goes to it; the others go onto its sides and are taken out, except junctions and points on the image edge. Points you didn't select stay, so selecting just a shape's rounded corners squares it out and leaves the rest of its outline where it is.
- **Bevel** (B), like Blender's: cuts off the selected corners. Move the mouse away from them for a bigger cut, scroll for more segments (a round corner), then click or press Enter; Esc or a right click puts it back.
- Hold **Shift** while dragging points to move them straight across or straight down. The way the drag first goes picks which, and it stays locked to that while Shift is held.
- **Position** (P) now works on the flat stretches of a print on a curved part, like the front of a minifig's hips. Where it can't (points on the curve), it says so in a short note under the picture instead of a box that stayed open.

3D:
- **Legs**, next to **Minifig**: with a minifig's hips or a leg open, shows the hips and both legs together in their places (printed or plain), to see the whole of a print that runs over them. Click one to edit it.

Fixed:
- A double-click to add a point to a line no longer misses now and then: the picture moved between the two clicks when the first one changed the message line above it or the bar below it. Both now keep their height; a long message or a bar with more tools spreads over the edge of the picture instead.

Text as font letters:
- A one-line word inside a frame of the same colour (a sign, a label) is now redrawn in the font too. It was skipped as "letters run into other shapes".

## 0.22.0

Vectors:
- The editor now fills the whole picture area whatever the shape of the image, so a long, narrow print has room round it to pan, zoom and select in.
- **Dissolve** (X), like Blender's Limited Dissolve: of the selected points, or all points of the selected lines, the ones where the line runs on almost straight (turns less than 5°) go. Line ends, junctions and points on the image edge stay.
- **Circle** is round on the part: where the picture is stretched on the part (a 1:2 image on a 2 x 3 tile, the eyes on a head), it makes the ellipse in the picture that comes out round.

Text as font letters:
- Any installed font can be picked under **Font** (*All installed fonts*), not only the ones Auto tries; Auto now tries Times and Georgia in their regular weight too.
- Small marks over the letters that aren't theirs, like the x's over "SUGAR", no longer count as part of the letters (as the dot of an i would), so the word fits its font and the marks are traced on their own.

## 0.21.1

Fixed: a part made with **Import custom part** (your own image, with or without a mesh) can now go into a project, so your work on it is saved and opens again after a restart. Imported images are kept in the Library under their own names instead of only until the app closes; with a project open, use **Add to project** under Save.

## 0.21.0

New: **Text as font letters** (under Vectorizing). Words in the print are recognised and each letter is redrawn from an installed font's outlines, so lettering comes out clean, with straight strokes exactly straight. Pick the font, or let the app choose the one that fits best. Off by default.

New: **Learned upscale (prototype, slow)** under Colours cleans up halftone dots, JPEG noise and soft lettering in small illustrated prints before the colours are reduced. It downloads its model once and takes a couple of minutes on a small print; the result is kept, so it only runs once per image. Off by default.

New: **Cut off edge contacts under** (under Vectorizing). A glow or a soft letter end that only just touches the edge of the image is cut off above it, so it no longer gets points stuck on the edge. Off by default.

Vectors:
- **Connect** (J) draws a straight line between two selected points on an area's outline and splits the area in two. **Cut** (K) does the same and gives the smaller piece to the area next to it, for example to cut a letter off the edge of the image.
- **Delete** on yellow points on the image edge also removes the lines from them into the picture, so a strip along the edge joins the area next to it.
- Areas that touch themselves at a single point, for example after merging two points on the edge, no longer turn red and block saving.
- **Position** (P, or double-click a selected point) types a point's position in LDU on flat prints.
- A bar under the picture shows what you can do with the selection, with its keys. New keys: C Circle, R Relax, E Space.
- You can pan past the edges of the image, to reach points on the edge.
- **Align** points: **H** puts the selected points on the first selected point's horizontal line, **V** on its vertical, and **A** (Align to line) on the line through the first two selected points. Points on the image edge only slide along it.
- **Draw** (D): click points one by one. Start on a point of an area's outline and end on another point of it, and the line, with all its bends, splits the area in two, like Connect. Start away from the lines and click the first point again (or press Enter), and you get a new area inside the one you drew in, for a shape the trace missed. A new area takes its colour from the picture under it. Backspace takes the last point back, Esc stops.
- Fixed: a point added by double-clicking a line now shows straight away, instead of after the next click.

New: **Edge fill** under Placement, for parts whose surface reaches past the texture's edge. **Neighbour** (the new default) carries wide areas such as a background on to the part's edge, but a thin stroke that only touches the texture's edge now stops there instead of streaking out to the part's edge; the area next to it fills its bit. **Repeat edge** is how it was, and **Part colour** leaves the strip unprinted.

New: **Change fit…** can turn the original part in quarter turns about X, Y and Z before it is fitted. Use it when the Builder app's model faces another way than the LDraw part and the print lands on the wrong side, as on round parts like the ball joint 32474. The Original model in 3D shows the turn.

Fixed: curved parts built from several pieces (such as the dog 69962) no longer have hairline cracks or T-junctions where the pieces meet each other or the plain part. Corners that were a fraction of an LDU apart are joined, and a long edge met by shorter ones is cut at their corners. Open edges on the dog went from about 3,500 to none.

Fixed: the **Original model** in 3D now shows the print moved and scaled by **Placement**, as the part is saved, instead of where the texture puts it.

Changing the number of colours, or keeping, dropping or splitting one, is now close to instant (from several seconds), and the app starts faster. The Save box says which folder a part is saved to, with an **Open** button.

## 0.20.8

The Library now shows the green **LDraw** label too, on textures whose part LDraw already has. Above both the Project and the Library list: a filter for **In LDraw** / **Not in LDraw**, and **Texture | Part** to show a picture of each part instead of its texture. The Library lists much faster (a fraction of a second instead of several seconds with many textures). Fixed: hovering a part in the project list that is in LDraw no longer makes the list jump.

## 0.20.7

Parts in your project that LDraw already has now show the green **LDraw** label in the list on the left, as in the Builder app's list. Parts submitted to the Parts Tracker count as in LDraw once your unofficial parts are up to date: the new **Download latest** button next to Unofficial parts in Settings fetches the Parts Tracker's ldrawunf.zip and uses it, and Settings shows how old the one you have is. Dialogs have a × in the top right corner to close them.

Vectors: **Ctrl +** and **Ctrl −** grow and shrink a point selection along the lines, and **L** selects the points between selected points on a line (with one point selected, the whole line up to where it branches).

## 0.20.6

Vectors: editing no longer waits. Moving a point used to dim the view under "Converting…" until the part was rebuilt; now you can keep editing straight away while the result catches up, with a small "Updating…" note in the corner. Rebuilding is also several times faster, most of all on arms and other curved parts. Points selected with a box or Ctrl/Cmd-click now move together when you drag one of them.

Colours now snap to LEGO's own ink colours as well as LDraw's, so prints get the colour codes LEGO's official patterns use far more often (black no longer comes out as Titanium Metallic).

## 0.20.5

Fixed: colours you changed on a project part went back to the detected ones when you opened the part again, or switched between its front and back.

## 0.20.4

Fixed: a thin frame of part colour round prints whose texture has a faint outer edge (36036), and part colour where a part's surface reaches past the edge of the texture; prints that run to the edge of their texture now run on to the edge of the part. Flat areas of a printed surface are no longer cut into needless triangles (15068). Front and back of a part each keep their own number of colours. Zooming out shows the whole image on wide screens, and the Preview colour for 16 field stays next to its label when the window is narrow.

Fixed: saving a minifig torso or head could fail with "StopIteration". Parts fetched from the Builder app or imported from LDD no longer go missing when you change **Save .dat files to**: they now have a folder of their own, and parts fetched before this update are still found where they are. **Mirror on part** only shows on parts it works on.

## 0.20.3

The version number is now shown at the top right. New **Report a problem** button next to it: it saves a zip to your Downloads folder with the error log, the version, your settings and the part you have open, ready to attach to a bug report. Errors are now written to a log (`logs` next to the settings), and error messages say where in the app they happened, so a bare "StopIteration" now comes with the place it came from.

## 0.20.2

Fitting a part is much faster (the 4x4 dish went from over a minute to a couple of seconds) and shows a progress bar while it runs, with Cancel. Parts you fetch or import are fitted in the background straight away, so they usually open at once. Fixed: red teeth on the rim of the inverted dish (3960), and the shared base panel staying open after closing a project.

## 0.20.1

Builder app, Parts: the search narrows what you see inside a part too. Only the versions with every word you typed are shown (words in the part's own name or number keep them all), the list says how many versions of each part match, and the part you have open follows the search as you change it.

## 0.20.0

Searching finds more: the Library looks in the part, the face, the names of the elements that carry a print and the sets they are in, and the Builder app's set and part searches look in what the part index knows is in them. Several words must all match, in any order. + Add parts now has three entries: the Builder app (with Part by ID inside it), Lego Digital Designer, and Import custom part, which takes your own image, mesh or both and replaces Open an image, the Library's drop box and + Custom part. Fetching a decoration by ID on its own also fetches the part it goes on, so it opens straight away.

## 0.19.0

Library: view it by part, as a grid of pictures (with a size slider) or as one list; the choice is remembered. After fetching or importing into the Library, only the textures just brought in show until you press Show all. The Library now starts empty: it lists the prints you fetch from sets, stickers and LDD, and no textures folder is needed.

## 0.18.8

Vectors: Circle, Relax and Space (like Blender's LoopTools) for the selected points and lines. Placement now moves and scales the finished outlines instead of the image: no more streaks at the edges of prints on parts like 15068, a new "Stretch the print over the whole surface" option, and editing vectors no longer locks Placement. The Library starts empty: the sample textures are no longer listed unless you pick their folder.

## 0.18.7

Vectors: points on the outer border of prints that reach past the texture (15068) slide along it instead of jumping onto the texture's edge.

## 0.18.6

Vectors: a box (or Ctrl/Cmd-click) selects any number of points to merge into one or delete; Wireframe shows the triangles the outlines make, under the lines.

## 0.18.5

One zoom for every 2D view: switching between Vectors, Overlay, Side by side and Result keeps the same area, and all of them zoom out smaller than the frame.

## 0.18.4

Vectors: merging no longer leaves an area squeezed flat between two lines (shown red); the lines become one.

## 0.18.3

Vectors: Merge joins two points on lines leaving the same junction, closing the sliver between them; the junction moves up to the merged point.

## 0.18.2

Prints on curved parts (animals, arms) are cut only along the part's own triangles: no more grid of small squares, far fewer faces.

## 0.18.1

The wheel zooms in every view (Side by side, Overlay, Result too, and Vectors out to the whole image); Ctrl/Cmd-click picks the second vector point.

## 0.18.0

Shared bases made on their own; clearer symmetry clicks; prints on LDraw's patternable areas only.

## 0.17.0

Vectors: box select and Ctrl/Cmd-click; Mirror on part, for mirror areas apart in the texture.

## 0.16.0

Shared bases: click triangles in or out, a symmetric base with mirrored prints; Mirror for selected vector lines.

## 0.15.0

Shared base for prints of a part not in LDraw: the plain part once, each print only where it paints; Save all.

## 0.14.0

Parts not in LDraw: marked "Autoconverted", saved as a clean part plus pattern subfiles, multi-colour moulds in their own colours.

## 0.13.0

LDraw library as complete.zip, no unzipping needed; unofficial parts (a folder or ldrawunf.zip).

## 0.12.0

Cleaner patterns: plain areas as primitives and quads, and a 3D part tree to show and hide.

## 0.11.0

Symmetric prints: one half in a subpart, drawn twice, mirrored.

## 0.10.1

Rebrickable button: opens the part you are working on, or its mould.

## 0.10.0

**Find a part in every set.** The Builder app window has a new **Parts** mode next
to **Sets**: search a part by number or name (3626, "torso", an assembly like
76382) and see every colour and print of it across all 1,980 sets with 3D
instructions, then fetch any of them in one go, even from different sets. The
list of which sets hold which parts comes with the app, so the search works
straight away and offline. Prints Rebrickable lists that no set has, and
textures of yours that no set has, can be shown too.

- **What you have already is easy to see:** parts your LDraw library has get a
  green "✓ LDraw" label (with the part number) and border, and prints whose
  textures you have a blue "Have" label. The part list counts the versions
  that are in LDraw.
- **LDraw-style names:** a printed part's title is now written the way LDraw
  names prints, from Rebrickable's name for it, e.g. "Minifig Head with Brown
  Eyebrows, Peach Lips, Beauty Mark, Neutral / Angry Pattern" or
  "Tile  1 x  1 Round with Gauge and Red Pointer Pattern", instead of
  "… with Pattern 1030567".
- **Pictures or a list:** the Builder app parts open as a grid of pictures
  with a size slider, or as a compact list. The filters are simple
  dropdowns (Printed, Have, In Builder app, In LDraw) with a Reset.
- **A new top bar:** the open project and its menu (New, Open, Recent,
  Close) are always in view, every way to add parts is under **+ Add parts**
  (Builder app, by ID, LDD, an image), and Settings is always on the right.
- **Remembers how you left it:** the tab, filters, list or grid, open groups
  and the like are kept between runs.
- **Faster Library:** opening a big group (thousands of torsos) only reads the
  textures it shows.

Fixes:

- Switching projects could save the open part's settings into the new
  project and show an error ("no part … in the project").
- A Library group whose textures can't be loaded says what went wrong and
  offers Retry, instead of staying empty.
- Colours that are almost the same (Blue and Blue Violet) no longer swap
  between runs: the more common one is picked.
