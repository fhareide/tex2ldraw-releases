"""A part LDraw lacks, written the way the library builds patterned and multi-colour parts.

For a mould built from its original geometry (autoparts.fit_original) whose print is laid
over its plain objects (Shell, Exp_ColorChange_1, ...), a save writes:

- the clean part, <mould>.dat: every colour region (one OBJ object each) in subfiles,
  "s\\<mould>sNN.dat", split into the region without its patternable surfaces and the
  patternable surfaces themselves, all referenced in colour 16;
- the patterned part (the name saved under): the same plain subfiles, but each region's
  patternable surfaces replaced by "s\\<pattern>sNN.dat" (the same NN) holding the print,
  its unprinted faces in 16. Each reference carries its region's colour, from the
  element's materials (autoparts.region_colors): the colour changes stay in the
  references, the subfiles stay colourless.

This is how 69060 (Animal Reindeer) and 51538p01 are made: s00 without the patternable
surfaces, s02.. the eye, nose and neck areas, and the pattern replacing only those.

Patternable surfaces are the UV islands any known print of the mould paints on (every
texture of the design in the texture folders, not only this one), so the clean part
stays the same for all of its prints. A mould with a frozen shared base (bases.py) uses
its patches instead: only the triangles the family's prints paint, one subfile per patch,
and a print replaces only the patches it paints. On a symmetric base (bases.py, mirror.py)
a print that is the same on both sides of a patch is written as its half, drawn twice, and
one that is the same on a pair of patches as one of them, drawn again mirrored
(mirror_score decides, the caller says which: build's `mirrors`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

REGION_TITLES = {"Shell": "Main Colour"}


@dataclass
class Region:
    """One OBJ object of the part: its triangles, which UV island each is on, and which islands are patternable."""
    name: str
    key: str                      # as the part spec's faces name it ("Shell", "Shell@uv1")
    tris: np.ndarray              # (n, 3, 3) LDraw coords
    island: np.ndarray            # (n,) island number per triangle
    patternable: set[int] = field(default_factory=set)
    flat: np.ndarray | None = None  # (n,) no UV area: never a print cell, so never patternable
    patch: np.ndarray | None = None  # (n,) a shared base's patch per triangle, -1 off it (islands unused)

    def on_pattern(self) -> np.ndarray:
        """Which triangles the patternable surfaces are made of."""
        on = self.patch >= 0 if self.patch is not None else np.isin(self.island, list(self.patternable))
        return on & ~self.flat if self.flat is not None else on

    def groups(self) -> list[tuple[str, np.ndarray]]:
        """(what, triangles) of each subfile the region is written as: the region without its
        patternable surfaces, then those (one subfile, or one per patch of a shared base)."""
        on = self.on_pattern()
        out = [("without Patternable Surfaces", ~on)]
        if self.patch is None:
            return out + [("Patternable Surfaces", on)]
        return out + [(f"Patternable Surface {k + 1}", on & (self.patch == k)) for k in self.patches()]

    def patches(self) -> list[int]:
        return sorted(set(self.patch[self.on_pattern()].tolist())) if self.patch is not None else []

    def group(self, patch: int) -> int:
        """The group (groups()) a base patch is written in, 0 off the base."""
        return self.patches().index(patch) + 1 if patch in self.patches() else 0

    @property
    def title(self) -> str:
        if self.name in REGION_TITLES:
            return REGION_TITLES[self.name]
        return "Colour Region " + self.name.rsplit("_", 1)[-1] if self.name.startswith("Exp_ColorChange_") else self.name


def uv_islands(uvs: np.ndarray) -> np.ndarray:
    """Island number per triangle: triangles sharing a UV edge are one island."""
    n = len(uvs)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    key = lambda p: (round(float(p[0]), 5), round(float(p[1]), 5))
    edges: dict = {}
    for i, t in enumerate(uvs):
        for a in range(3):
            e = frozenset((key(t[a]), key(t[(a + 1) % 3])))
            if len(e) == 2:
                edges.setdefault(e, []).append(i)
    for tris in edges.values():
        for j in tris[1:]:
            parent[find(j)] = find(tris[0])
    roots = {}
    return np.array([roots.setdefault(find(i), len(roots)) for i in range(n)], int)


def printed_islands(uvs: np.ndarray, island: np.ndarray, images: list[str], size: int = 512) -> set[int]:
    """Islands on which any of the images has an opaque pixel."""
    from PIL import Image, ImageDraw
    out: set[int] = set()
    for path in images:
        try:
            alpha = np.asarray(Image.open(path).convert("RGBA").resize((size, size)))[..., 3] > 0
        except OSError:
            continue
        for k in set(island.tolist()) - out:
            mask = Image.new("L", (size, size), 0)
            draw = ImageDraw.Draw(mask)
            for t in uvs[island == k]:
                draw.polygon([(u * size, (1 - v) * size) for u, v in t], fill=1)
            if (np.asarray(mask, bool) & alpha).any():
                out.add(k)
    return out


def regions(objs: dict, keys: list[str], images: list[str], base: dict | None = None) -> list[Region]:
    """The print's objects as regions, their patternable islands from the known prints, or
    their patches from the mould's frozen shared base (bases.py) when given."""
    from .geomdump import joined, object_name
    out = []
    for key in keys:
        m = joined(objs, key)
        e1, e2 = m.uvs[:, 1] - m.uvs[:, 0], m.uvs[:, 2] - m.uvs[:, 0]
        flat = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) * 512 * 512 < 2e-6
        if base:
            out.append(Region(object_name(key), key, m.tris, np.zeros(len(m.tris), int), set(), flat,
                              np.asarray(base["patch"][key], int)))
            continue
        island = uv_islands(m.uvs)
        out.append(Region(object_name(key), key, m.tris, island, printed_islands(m.uvs, island, images), flat))
    return out


def face_region(faces: list, surface, regs: list[Region]) -> list[tuple[int, int]]:
    """(region, group) for each pattern face, from its cell: cell.parent is the region
    (autoparts.fit_original); the group is the subfile of the region's groups() the face
    belongs in, 0 when it is off the patternable surfaces. With a shared base the cell
    knows its patch, else its island is the one nearest the cell in 3D."""
    from .lego_parts import _closest
    cache: dict[int, tuple[int, int]] = {}
    out = []
    for f in faces:
        c = f[2] if len(f) > 2 else None
        if c not in cache:
            cell = surface.cells[c]
            r = cell.parent if 0 <= cell.parent < len(regs) else 0
            if regs[r].patch is not None:
                cache[c] = (r, regs[r].group(cell.patch))
            else:
                p = cell.map(np.asarray(f[1], float).mean(0)[None])
                _, k = _closest(p, regs[r].tris)
                cache[c] = (r, int(int(regs[r].island[k[0]]) in regs[r].patternable))
        out.append(cache[c])
    return out


def mirror_score(faces: list, cells: list, a: list[int], b: list[int], plane: float) -> float:
    """How much of the print on faces a (by area) has its mirror image across x = plane on a face
    of b of the same colour, and the other way round (b = a: the print is symmetric in itself).
    faces: (code, px polygon, cell); cells: their surface's cells (cells of a symmetric base never
    cross the middle, so each sample lands on one cell)."""
    from shapely import contains_xy
    from shapely.geometry import Polygon

    def table(idx):
        by: dict = {}
        for i in idx:
            by.setdefault(faces[i][2], []).append(i)
        out = []
        for c, fs in by.items():
            A = np.asarray(cells[c].affine, float)
            out.append((A, np.linalg.pinv(A[:, :2]), Polygon(cells[c].poly).buffer(1e-3),
                        [(Polygon(np.asarray(faces[i][1], float)).buffer(1e-6), int(faces[i][0])) for i in fs]))
        return out

    def one_way(src, dst) -> tuple[float, float]:
        targets, hit, total = table(dst), 0.0, 0.0
        for i in src:
            code, pts, c = int(faces[i][0]), np.asarray(faces[i][1], float), faces[i][2]
            area = abs(Polygon(pts).area)
            if area <= 0:
                continue
            mid = pts.mean(0)
            samples = np.vstack([mid, (pts + mid) / 2])
            A = np.asarray(cells[c].affine, float)
            p3 = np.c_[samples, np.ones(len(samples))] @ A.T
            p3[:, 0] = 2 * plane - p3[:, 0]
            found = np.full(len(samples), -1)
            for TA, pinv, cpoly, fl in targets:
                todo = found < 0
                if not todo.any():
                    break
                q = (p3[todo] - TA[:, 2]) @ pinv.T
                off = np.linalg.norm(q @ TA[:, :2].T + TA[:, 2] - p3[todo], axis=1)
                inside = (off < 0.05) & contains_xy(cpoly, q[:, 0], q[:, 1])
                for j, qq in zip(np.flatnonzero(todo)[inside], q[inside]):
                    found[j] = next((fc for fp, fc in fl if contains_xy(fp, qq[0], qq[1])), -2)
            w = area / len(samples)
            hit += w * int((found == code).sum())
            total += w * len(samples)
        return hit, total

    h1, t1 = one_way(a, b)
    h2, t2 = one_way(b, a) if b != a else (0.0, 0.0)
    return (h1 + h2) / (t1 + t2) if t1 + t2 else 0.0


def _mirror_ref(color: int, name: str, plane: float) -> str:
    """name drawn mirrored across x = plane."""
    x = 2 * plane
    return f"1 {color} {0 if abs(x) < 1e-9 else round(x, 4):g} 0 0 -1 0 0 0 1 0 0 0 1 {name}"


@dataclass
class Files:
    clean: tuple[str, str]                                            # (name, text) of <mould>.dat
    subfiles: list[tuple[str, str]]                                   # the clean part's subfiles
    pattern: list[tuple[str, str]]                                    # the pattern subfiles
    refs: list[str]                                                   # the patterned part's lines
    faces: int


def _ref(color: int, name: str) -> str:
    return f"1 {color} 0 0 0 1 0 0 0 1 0 0 0 1 {name}"


def build(mould: str, title: str, pattern_name: str, regs: list[Region], region_faces: list[tuple[int, int, list[str]]],
          colors: dict[str, int], header, shared: list[str], pattern_cond: bool = True,
          mirrors: dict | None = None, plane: float = 0.0, angles=None) -> Files:
    """The files for a patterned part pattern_name of mould (see the module doc).

    region_faces: (region, group, face lines) of the print on each patternable surface it
    paints (group: Region.groups()); the others stay the clean part's subfiles.
    colors: {object: LDraw colour} of the regions not in the part colour.
    shared: lines both the clean and the patterned part keep as they are (the mould's other
    objects, its conditional lines).
    mirrors: {(region, group): "half"} for a group whose lines are its half, drawn twice
    (once mirrored across x = plane), or {(region, group): (region2, group2)} for one drawn as
    group2's pattern mirrored (its own lines are not written).
    angles: the edge and conditional lines' angles (ldraw_out.EdgeAngles). Each subfile carries
    the lines of the edges of its own faces, as Edger2 adds them, and a pattern subfile the same
    lines as the subfile it stands in for; the shared lines' own edges stay with them
    (releases issue #43)."""
    from dataclasses import replace
    from .lego_parts import _plain
    from .ldraw_out import PartHeader, edge_lines, part_text
    stem = pattern_name[:-4] if pattern_name.lower().endswith(".dat") else pattern_name
    h = header or PartHeader()
    sub_header = lambda name, t: PartHeader(title=t, name=name, author=h.author, username=h.username,
                                            org="Unofficial_Subpart", license=h.license)
    subfiles, pattern, clean_refs, refs, n_faces = [], [], [], [], 0
    mirrors = mirrors or {}
    numbers, number = {}, 0  # (region, group) -> its subfile number
    for r, reg in enumerate(regs):
        for g, (_, mask) in enumerate(reg.groups()):
            if mask.any():
                number += 1
                numbers[(r, g)] = number
    printed = {(i, j) for i, j, fl in region_faces if fl}
    # the edges of every subfile's faces and of the shared ones, measured on the whole part
    own = [[_plain(t) for t in reg.tris[mask]] for reg in regs for _, mask in reg.groups() if mask.any()]
    shared_faces = [line for line in shared if not line.startswith(("2 ", "5 "))]
    *edges, shared_edges = edge_lines(own + [shared_faces], angles)
    shared = shared_faces + shared_edges
    target = lambda rg: (f"s\\{stem}s{numbers[rg]:02d}.dat" if rg in printed else f"s\\{mould}s{numbers[rg]:02d}.dat")
    number = 0
    for r, reg in enumerate(regs):
        color = colors.get(reg.name, 16)
        for g, (what, mask) in enumerate(reg.groups()):
            tris = reg.tris[mask]
            if not len(tris):
                continue
            number += 1
            name = f"s\\{mould}s{number:02d}.dat"
            text, _ = part_text([], header=sub_header(name, f"~{title} {reg.title} {what}"),
                                base_lines=[_plain(t) for t in tris] + edges[number - 1], cond_lines=False)
            subfiles.append((name, text))
            clean_refs.append(_ref(16, name))
            how = mirrors.get((r, g)) if g else None
            if isinstance(how, tuple) and how in numbers:  # the mirror image of another group's print
                refs.append(_mirror_ref(color, target(how), plane))
                continue
            lines = [l for i, j, fl in region_faces if i == r and j == g for l in fl] if g else []
            if lines:  # this print's faces on the region's patternable surfaces, in place of them
                pname = f"s\\{stem}s{number:02d}.dat"
                # a half drawn twice would draw its edges twice: they go in the part itself then
                ptext, n = part_text([("Pattern", lines)], base_lines=[] if how == "half" else edges[number - 1],
                                     header=sub_header(pname, f"~{h.title or title} {reg.title} Pattern"
                                                                + (f" {what.rsplit(' ', 1)[-1]}" if reg.patch is not None else "")
                                                                + (" - Half" if how == "half" else "")),
                                     cond_lines=pattern_cond)
                pattern.append((pname, ptext))
                refs.append(_ref(color, pname))
                if how == "half":
                    refs.append(_mirror_ref(color, pname, plane))
                    refs += edges[number - 1]
                n_faces += n
            else:
                refs.append(_ref(color, name))
    clean_name = f"{mould}.dat"
    clean_header = replace(h, title=title, name=clean_name, keywords=[], history=[], help=[])
    clean_text, _ = part_text([], header=clean_header, base_lines=clean_refs + shared, cond_lines=False)
    return Files((clean_name, clean_text), subfiles, pattern, refs + shared, n_faces)
