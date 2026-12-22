"""Map 2D faces onto a part surface and write LDraw .dat files."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import numpy as np

STUD = 20.0
LICENSE = "Licensed under CC BY 4.0 : see CAreadme.txt"


def _cross3(a, b):
    """np.cross for two 3-vectors, the same numbers without np.cross's overhead (it runs in hot loops)."""
    a1, a2, a3 = float(a[0]), float(a[1]), float(a[2])
    b1, b2, b3 = float(b[0]), float(b[1]), float(b[2])
    return np.array((a2 * b3 - a3 * b2, a3 * b1 - a1 * b3, a1 * b2 - a2 * b1))


@dataclass
class PartHeader:
    """A part's header lines, in the order the LDraw file format's header spec gives.

    author is the real name and username the LDraw.org login: "0 Author: Real Name [username]".
    keywords are single words or phrases; they are joined with commas onto as many
    !KEYWORDS lines as they need. help and history are one line each.
    """
    title: str = ""
    name: str = ""
    author: str = ""
    username: str = ""
    org: str = "Unofficial_Part"
    license: str = LICENSE
    help: list[str] = field(default_factory=list)
    category: str = ""
    keywords: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)

    def author_line(self) -> str:
        who = self.author.strip()
        if self.username.strip() and "[" not in who:
            who = f"{who} [{self.username.strip()}]".strip()
        return who

    def lines(self) -> list[str]:
        out = [f"0 {self.title}", f"0 Name: {self.name}"]
        if self.author_line():
            out.append(f"0 Author: {self.author_line()}")
        out.append(f"0 !LDRAW_ORG {self.org}")
        if self.license:
            out.append(f"0 !LICENSE {self.license}")
        if self.help:
            out += [""] + [f"0 !HELP {h}" for h in self.help]
        out += ["", "0 BFC CERTIFY CCW", ""]
        meta = [f"0 !CATEGORY {self.category}"] if self.category else []
        meta += keyword_lines(self.keywords)
        meta += [f"0 !HISTORY {h}" for h in self.history]
        return out + (meta + [""] if meta else [])

    def merged(self, meta: list[str] | None) -> "PartHeader":
        """This header with the generated header lines in meta (!HELP, !KEYWORDS, !CATEGORY) added
        first: generated help and keywords come before the user's, a user's category wins."""
        if not meta:
            return self
        got, _ = parse_header(["0 x", "0 Name: x"] + list(meta))
        return replace(self, help=_unique(got.help + self.help), keywords=_unique(got.keywords + self.keywords),
                       category=self.category or got.category)


def _unique(items: list[str]) -> list[str]:
    seen, out = set(), []
    for x in items:
        x = x.strip()
        if x and x.lower() not in seen:
            seen.add(x.lower())
            out.append(x)
    return out


def keyword_lines(words: list[str], width: int = 80) -> list[str]:
    """!KEYWORDS lines for these words, each line at most `width` characters where it can be."""
    out, cur = [], []
    for w in _unique(words):
        if cur and len("0 !KEYWORDS " + ", ".join(cur + [w])) > width:
            out.append("0 !KEYWORDS " + ", ".join(cur))
            cur = []
        cur.append(w)
    if cur:
        out.append("0 !KEYWORDS " + ", ".join(cur))
    return out


_AUTHOR_RE = re.compile(r"^(.*?)\s*\[([^\]]*)\]\s*$")


def parse_header(text) -> tuple[PartHeader, int]:
    """(header, index of the first body line) of a part's text or list of lines.

    The header is the leading run of known header lines and blank lines; the first
    other line (a comment, a subfile, a face) starts the body. Lines it does not know
    the meaning of (!CMDLINE, BFC) are left to be written again from the header.
    """
    lines = text.splitlines() if isinstance(text, str) else list(text)
    h = PartHeader(license="")
    i = 0
    if lines and lines[0].startswith("0 ") and not lines[0].startswith("0 //"):
        h.title = lines[0][2:].strip()
        i = 1
    while i < len(lines):
        t = lines[i].strip()
        if not t:
            i += 1
            continue
        if not t.startswith("0 "):
            break
        rest = t[2:].strip()
        key, _, val = rest.partition(" ")
        val = val.strip()
        if key == "Name:":
            h.name = val
        elif key == "Author:":
            m = _AUTHOR_RE.match(val)
            h.author, h.username = (m.group(1).strip(), m.group(2).strip()) if m else (val, "")
        elif key == "!LDRAW_ORG":
            h.org = val
        elif key == "!LICENSE":
            h.license = val
        elif key == "!HELP":
            h.help.append(val)
        elif key == "!CATEGORY":
            h.category = val
        elif key == "!KEYWORDS":
            h.keywords += [w.strip() for w in val.split(",") if w.strip()]
        elif key == "!HISTORY":
            h.history.append(val)
        elif key in ("BFC", "!CMDLINE"):
            pass
        else:
            break
        i += 1
    return h, i


@dataclass
class FacePlacement:
    """Image (x right, y down) spans origin -> origin+u (x) and origin+v (y).

    Faces are built so they are visible from the side where the image reads
    the right way round: clockwise as that viewer sees them, i.e. positive
    shoelace area in image coords. part_text turns them round, since parts are
    written BFC CERTIFY CCW.
    """
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray

    @classmethod
    def tile_top(cls, studs_x: float, studs_z: float) -> "FacePlacement":
        w, d = studs_x * STUD, studs_z * STUD
        # Seen from above with the part's front (-Z) nearest the viewer.
        return cls(np.array([-w / 2, 0, d / 2]), np.array([w, 0, 0]), np.array([0, 0, -d]))

    @classmethod
    def front(cls, width: float, height: float, z: float, top_y: float = 0.0) -> "FacePlacement":
        """Vertical face at constant z facing -Z (the LDraw front)."""
        return cls(np.array([-width / 2, top_y, z]), np.array([width, 0, 0]), np.array([0, height, 0]))

    def map(self, pts: np.ndarray, img_w: float, img_h: float) -> np.ndarray:
        return (self.origin + np.outer(pts[:, 0] / img_w, self.u) + np.outer(pts[:, 1] / img_h, self.v))


def _fmt(x: float, digits: int) -> str:
    s = f"{round(float(x), digits):.{digits}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def resolve_digits(digits: int | None) -> int:
    """digits, or the decimal places saved in the settings (config.digits) when None."""
    if digits is not None:
        return digits
    from . import config
    return config.digits()


def face_lines(faces, mapper, *, main_color: int | None = None, digits: int | None = None,
               prims=None) -> list[str]:
    """LDraw type 3/4 lines. mapper(points, cell) -> (n, 3) LDraw coords; cell is None for flat parts.

    prims (prims.Prim): written as type 1 lines in place of their faces, each
    one only when all its faces are among `faces`.
    digits: decimal places of the coordinates; None takes the settings' (config.digits).
    """
    digits = resolve_digits(digits)
    out = []
    skip = set()
    if prims:
        from .prims import prim_line
        have = {id(f) for f in faces}
        for p in prims:
            if p.faces and all(id(f) in have for f in p.faces):
                c = 16 if main_color is not None and p.code == main_color else p.code
                out.append(prim_line(p, mapper, c, digits))
                skip |= {id(f) for f in p.faces}
    for f in faces:
        if id(f) in skip:
            continue
        code, pts = f[0], f[1]
        c = 16 if main_color is not None and code == main_color else code
        xyz = mapper(pts, f[2] if len(f) > 2 else None)
        out.append(f"{len(pts)} {c} " + " ".join(_fmt(v, digits) for p in xyz for v in p))
    return out


def ccw_line(line: str) -> str:
    """A type 3/4 line with its corners in reverse order: the same face, wound the other way.

    Faces are built clockwise (as seen from the front) and parts are written
    BFC CERTIFY CCW, so every face line goes through this on its way out.
    Other lines are returned as they are: subfiles carry their own winding,
    and lines and conditional lines have none.
    """
    t = line.split()
    if not t or t[0] not in ("3", "4") or len(t) != 2 + 3 * int(t[0]):
        return line
    pts = [t[2 + 3 * k:5 + 3 * k] for k in range(int(t[0]))][::-1]
    return " ".join(t[:2] + [v for p in pts for v in p])


def close_cracks(groups: list[list[str]], weld: float = 0.006, tol: float = 0.002) -> list[list[str]]:
    """groups of lines with the cracks between their type 3/4 faces closed (releases issue #17):

    - corners closer than weld (LDU) become one, written alike. Each printed cell of a curved part
      maps its corners onto the part on its own, so a corner two cells share could come out a last
      digit apart, leaving every edge between them open;
    - a face with another face's corner lying inside one of its edges (a T-junction: subdivided
      printed cells are cut at their parents' edge midpoints, which the plain triangles beside
      them don't have) is split there into triangles, wound as it was.

    Faces left flat by welding go, and so does a face on the same corners as one before it (earlier
    groups first: the print's over the plain base's). Lines of other types stay as they are.
    """
    from scipy.spatial import cKDTree
    parsed, toks, coords = [], [], []
    for g in groups:
        for line in g:
            t = line.split()
            if not t or t[0] not in ("3", "4") or len(t) != 2 + 3 * int(t[0]):
                parsed.append(None)
                continue
            ids = []
            for k in range(int(t[0])):
                v = t[2 + 3 * k:5 + 3 * k]
                ids.append(len(coords))
                coords.append([float(x) for x in v])
                toks.append(v)
            parsed.append((t[1], ids))
    if not coords:
        return [list(g) for g in groups]
    # weld: every corner to the first of the ones within weld of it (chains of them too)
    C = np.asarray(coords)
    root = list(range(len(C)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for i, j in cKDTree(C).query_pairs(weld):
        a, b = find(i), find(j)
        if a != b:
            root[max(a, b)] = min(a, b)
    rep = [find(i) for i in range(len(C))]
    uniq = sorted(set(rep))
    at = {r: k for k, r in enumerate(uniq)}
    P = C[uniq]
    toks = [toks[r] for r in uniq]
    parsed = [None if f is None else (f[0], [at[rep[i]] for i in f[1]]) for f in parsed]
    tree = cKDTree(P)

    def on_edge(a: int, b: int) -> list[int]:
        A, B = P[a], P[b]
        d = B - A
        L2 = float(d @ d)
        if L2 < tol * tol:
            return []
        found = []
        for j in tree.query_ball_point((A + B) / 2, np.sqrt(L2) / 2 + tol):
            if j in (a, b):
                continue
            s = float((P[j] - A) @ d) / L2
            if 0 < s < 1 and np.linalg.norm(A + s * d - P[j]) < tol and min(s, 1 - s) * np.sqrt(L2) > tol:
                found.append((s, j))
        return [j for _, j in sorted(found)]

    def triangles(ring: list[int]) -> list[tuple[int, int, int]]:
        """Ear clipping of a convex ring with extra points on its sides: always at the corner whose
        ear has the widest smallest angle, never at a point lying straight on a side."""
        ring, out = list(ring), []

        def ear(i):
            u, v, w = P[ring[i - 1]], P[ring[i]], P[ring[(i + 1) % len(ring)]]
            e = [v - u, w - v, u - w]
            n = [np.linalg.norm(x) for x in e]
            if min(n) < 1e-12 or np.linalg.norm(_cross3(e[0], e[1])) < 1e-9 * n[0] * n[1] + 1e-12:
                return -1.0
            # its new side u-w must not run through another corner: what is left would be flat there
            for j in ring:
                if j not in (ring[i - 1], ring[i], ring[(i + 1) % len(ring)]):
                    s = float((P[j] - u) @ (w - u)) / n[2] ** 2
                    if 0 < s < 1 and np.linalg.norm(u + s * (w - u) - P[j]) < tol:
                        return -1.0
            ang = [np.arccos(np.clip(-(e[k] @ e[k - 1]) / (n[k] * n[k - 1]), -1, 1)) for k in range(3)]
            return min(ang)
        while len(ring) > 3:
            score = [ear(i) for i in range(len(ring))]
            i = int(np.argmax(score))
            if score[i] <= 0:
                return out  # what is left is flat: nothing to draw
            out.append((ring[i - 1], ring[i], ring[(i + 1) % len(ring)]))
            del ring[i]
        if ear(1) > 0:
            out.append(tuple(ring))
        return out

    # A face on the very corners of one already written goes: the same face twice (a plain base
    # triangle the print covers too, once a digit apart and now welded) only flickers.
    out, it, seen = [], iter(parsed), set()

    def emit(lines, color, ids):
        k = frozenset(ids)
        if k not in seen:
            seen.add(k)
            lines.append(f"{len(ids)} {color} " + " ".join(x for j in ids for x in toks[j]))
    for g in groups:
        lines = []
        for line in g:
            f = next(it)
            if f is None:
                lines.append(line)
                continue
            color, ids = f
            ids = [a for k, a in enumerate(ids) if a != ids[k - 1]]  # corners welded into one
            if len(ids) < 3:
                continue
            ring = []
            for k, a in enumerate(ids):
                ring.append(a)
                ring += on_edge(a, ids[(k + 1) % len(ids)])
            if len(ring) == len(ids):  # nothing on its edges: as it was, welded
                if len(ids) == 4 or triangles(ids):
                    emit(lines, color, ids)
                continue
            for tri in triangles(ring):
                emit(lines, color, tri)
        out.append(lines)
    return out


def drop_plain_corners(groups: list[list[str]], tol: float = 0.003, facets: list | None = None) -> list[list[str]]:
    """groups with every corner that has one colour all round it and adds nothing to the shape
    taken out (releases issue #39): a corner inside a flat patch, or one lying straight on a
    crease between two flat ones, is folded into a neighbour, and the triangles the folds leave
    are flipped two at a time (same colour, same plane) to their widest smallest angle.

    Run on lines close_cracks has welded: corners alike are written alike. Only triangles are
    changed (a quad that has to change is cut in two); a corner on an open edge (beside a subfile) or
    on a type 2 or 5 line stays, and so does every edge a type 2 or 5 line runs along. tol (LDU):
    how far a corner may lie off the planes it is folded into. facets: the part's faces under the
    print (merge_close_corners): a face that lies on one of them stays on one, so none ends up
    across the edge between two that are flat within tol (releases issue #56).
    """
    return _fold_corners(groups, tol=tol, facets=facets or [])


SHARP_DEG = 30.0  # facets meeting at this angle or more make a crease: the print's corners go onto it
GENTLE_REACH = 0.05  # LDU: how far onto a gentler facet line (where a round part's facets meet)


class _Facets:
    """The part's own faces under a print, each an (n, 3) convex LDraw polygon, for finding the
    ones a point lies on."""
    ON = 0.005  # a point this close to a facet lies on it

    def __init__(self, facets):
        self.polys = [np.asarray(f, float) for f in facets if len(f) >= 3]
        self.normals = []
        for f in self.polys:
            n = max((_cross3(f[1] - f[0], f[j] - f[0]) for j in range(2, len(f))), key=np.linalg.norm)
            self.normals.append(n / max(np.linalg.norm(n), 1e-12))
        self.tree = None
        self._on: dict = {}  # on(), by the point: the clean-up asks about the same corners again and again
        if self.polys:
            from scipy.spatial import cKDTree
            c = np.array([f.mean(0) for f in self.polys])
            self.radius = np.array([float(np.linalg.norm(f - m, axis=1).max()) for f, m in zip(self.polys, c)])
            self.reach = float(self.radius.max())
            self.centres, self.N = c, np.array(self.normals)
            self.d0 = np.einsum("ij,ij->i", self.N, np.array([f[0] for f in self.polys]))
            self.tree = cKDTree(c)

    def flats(self, q) -> set:
        """The flat stretches of the part q lies on: facets in one plane (their normals alike to
        four places) are one stretch, facets that only nearly are (a gently turning surface, with
        a conditional line between them) are not."""
        return {(tuple(np.round(self.normals[j], 4) + 0.0), round(float(self.d0[j]), 2)) for j in self.on(q)}

    def one_flat(self, pts) -> bool:
        """Whether a face on these corners lies on one flat stretch of the part."""
        return self.tree is not None and bool(set.intersection(*(self.flats(p) for p in pts)))

    def on(self, q) -> list[int]:
        """The facets q lies on (inside or on an edge)."""
        if self.tree is None:
            return []
        q = np.asarray(q, float)
        key = q.tobytes()
        got = self._on.get(key)
        if got is not None:
            return got
        # the facets near enough by their own size (one big facet makes the tree's reach wide), and
        # on whose plane q lies: one numpy step; the edge test then for the few left
        js = np.array(self.tree.query_ball_point(q, self.reach + 0.01), int)
        if len(js):
            js = js[np.linalg.norm(self.centres[js] - q, axis=1) <= self.radius[js] + 0.01]
            js = js[np.abs(self.N[js] @ q - self.d0[js]) <= self.ON]
        out = []
        for j in sorted(js.tolist()):
            f, n = self.polys[j], self.normals[j]
            r = q - float((q - f[0]) @ n) * n
            e = np.roll(f, -1, axis=0) - f
            if (np.cross(e, r - f) @ n > -self.ON * np.linalg.norm(e, axis=1)).all():
                out.append(j)
        self._on[key] = out
        return out

    def edges(self, j):
        f = self.polys[j]
        return list(zip(f, np.roll(f, -1, axis=0)))

    def bend(self, js) -> float:
        """The widest angle (degrees) between the facets js: 0 inside one, about 22.5 where a
        head's or a round part's facets meet, 90 at a box's edge."""
        return max((float(np.degrees(np.arccos(np.clip(self.normals[a] @ self.normals[b], -1, 1))))
                    for a in js for b in js if a < b), default=0.0)

    def reach_at(self, q, reach: float) -> float:
        """How far a corner may move onto the point q of the part's edges: reach where the facets
        meet at a crease, at most GENTLE_REACH where they meet at a gentle angle (releases issue
        #46: a head's or other round part's facet lines aren't edges to pull the print onto)."""
        return reach if self.bend(self.on(q)) >= SHARP_DEG else min(reach, GENTLE_REACH)


def snap_onto_edges(groups: list[list[str]], facets: list, reach: float = 0.25,
                    digits: int | None = None) -> list[list[str]]:
    """groups with each print corner that lies inside one of the part's facets, closer than reach
    (LDU) to one of its edges but to no corner on it, put on that edge (releases issue #41: the
    corners merge_close_corners has nothing to merge into). Run close_cracks after: it splits the
    faces across the edge at the corner's new place. The slivers along the edge the move leaves flat
    go here.

    A corner moves only where it can without folding anything: none of its faces turns over, and
    one the move leaves flat must lie along the edge with the corner landing between its other two.
    A corner on an open edge (beside a subfile), on a quad or on a type 2 or 5 line stays.
    """
    digits = resolve_digits(digits)
    under = _Facets(facets)
    if under.tree is None:
        return [list(g) for g in groups]
    faces, where, keep = [], {}, set()
    for g, lines in enumerate(groups):
        for n, line in enumerate(lines):
            t = line.split()
            if t and t[0] in ("2", "5") and len(t) >= 8:
                keep |= {tuple(t[2:5]), tuple(t[5:8])}
            elif t and t[0] in ("3", "4") and len(t) == 2 + 3 * int(t[0]):
                pts = [tuple(t[2 + 3 * k:5 + 3 * k]) for k in range(int(t[0]))]
                faces.append((g, n, t[1], pts))
                for p in pts:
                    where.setdefault(p, []).append(len(faces) - 1)
                if len(pts) == 4:
                    keep |= set(pts)
    count = {}
    for *_, pts in faces:
        for a, b in zip(pts, pts[1:] + pts[:1]):
            count[frozenset((a, b))] = count.get(frozenset((a, b)), 0) + 1
    keep |= {p for k, c in count.items() if c != 2 for p in k}
    pos = {p: np.array([float(x) for x in p]) for p in where}
    moved, flat = {}, set()

    def at(p):
        return moved.get(p, pos[p])
    # the faces' edges, to land on one of them rather than on the facet's own line (a hair off it)
    from scipy.spatial import cKDTree
    elist = [tuple(k) for k in count]
    mids = np.array([(pos[a] + pos[b]) / 2 for a, b in elist])
    half = max(float(np.linalg.norm(pos[a] - pos[b])) / 2 for a, b in elist)
    etree = cKDTree(mids)

    for p in where:
        if p in keep:
            continue
        q = pos[p]
        on = under.on(q)
        if len(on) != 1:
            continue  # on an edge already, or off the part's faces
        best = None
        for a, b in under.edges(on[0]):
            e = b - a
            L = float(np.linalg.norm(e))
            s = float((q - a) @ e) / (L * L)
            c = a + s * e
            d = float(np.linalg.norm(c - q))
            if d < under.reach_at(c, reach) and min(s, 1 - s) * L > reach and (best is None or d < best[0]):
                best = (d, c, a, b)
        if best is None:
            continue
        _, c, a, b = best
        # the face edge along the facet's edge that c falls on, across from p
        e = (b - a) / np.linalg.norm(b - a)
        land = None
        for k in etree.query_ball_point(c, half + reach):
            x, y = elist[k]
            if p in (x, y):
                continue
            X, Y = at(x), at(y)
            if max(np.linalg.norm(_cross3(X - a, e)), np.linalg.norm(_cross3(Y - a, e))) > 0.006:
                continue  # not along the facet's edge
            d = Y - X
            L = float(np.linalg.norm(d))
            s = float((q - X) @ d) / (L * L)
            if L > 1e-9 and min(s, 1 - s) * L > reach:
                land = X + s * d
                break
        if land is None:
            continue
        c = land
        ok, gone = True, set()
        for fi in where[p]:
            pts = faces[fi][3]
            o = [at(x) for x in pts if x != p]
            d = o[1] - o[0]
            L = float(np.linalg.norm(d))
            u = float((c - o[0]) @ d) / (L * L)
            if np.linalg.norm(o[0] + u * d - c) < 0.002:
                # flat now: fine only between its other two corners (a sliver along the edge: it goes)
                if 0 < u < 1:
                    gone.add(fi)
                    continue
                ok = False
                break
            old = np.array([at(x) for x in pts])
            new = np.array([c if x == p else at(x) for x in pts])
            n0 = _cross3(old[1] - old[0], old[2] - old[0])
            n1 = _cross3(new[1] - new[0], new[2] - new[0])
            if float(n1 @ n0) <= 1e-9 * float(n0 @ n0):
                ok = False  # it would turn over
                break
        if ok:
            moved[p] = c
            flat |= gone
    if not moved:
        return [list(g) for g in groups]
    text = {p: tuple(_fmt(v, digits) for v in c) for p, c in moved.items()}
    out = [list(g) for g in groups]
    for fi, (g, n, color, pts) in enumerate(faces):
        if fi in flat:  # a sliver along the edge, now flat
            out[g][n] = None
        elif any(p in text for p in pts):
            out[g][n] = f"{len(pts)} {color} " + " ".join(x for p in pts for x in text.get(p, p))
    return [[line for line in g if line is not None] for g in out]


def merge_close_corners(groups: list[list[str]], facets: list | None = None, reach: float = 0.25,
                        hair: float = 0.02, tol: float = 0.003) -> list[list[str]]:
    """groups with the print's corners that lie just off one of the part's own edges or corners
    merged into the corner beside them on it, whatever the colours (releases issues #40, #41).

    A print outline passing just by one of the part's edges or corners leaves a corner there a
    hair from the one on the edge (where the outline crosses it) or from the part's corner: two
    points almost alike, and a sliver between them. facets: the part's faces under the print, each
    an (n, 3) LDraw polygon. A corner goes into a neighbour closer than reach (LDU) that lies on
    more of them than it does: from inside a facet onto its edge or corner, from an edge onto its
    end. Any two corners closer than hair become one as well. The neighbour must lie in every plane
    the corner's faces are in, and the closest pairs go first, so the outline moves by less than
    reach and only next to the part's edges. Same rules as drop_plain_corners otherwise (run on
    welded lines; corners on open edges and on type 2 or 5 lines stay).
    """
    return _fold_corners(groups, tol=tol, reach=reach, hair=hair, facets=facets or [])


def repair_faces(groups: list[list[str]], straight: float = 179.0, warp: float = 0.5,
                 digits: int | None = None) -> list[list[str]]:
    """groups with the type 3/4 faces a part checker rejects made good, the surface unchanged
    but for hairs:

    - a triangle with a corner straight between the other two (over `straight` degrees: no
      area) goes; that corner is first moved onto the line between them, wherever it is written,
      so the faces beside it close the gap (run close_cracks after: the face along the long
      edge is split there);
    - a quad with a straight or inward corner, or twisted more than `warp` degrees across a
      diagonal, is written as two triangles, cut from its widest corner.

    Other lines stay as they are."""
    d = resolve_digits(digits)

    def parse(line):
        t = line.split()
        if not t or t[0] not in ("3", "4") or len(t) != 2 + 3 * int(t[0]):
            return None
        return t, np.array(t[2:], float).reshape(-1, 3)

    def angles(P):
        out = []
        for k in range(len(P)):
            u, v = P[k - 1] - P[k], P[(k + 1) % len(P)] - P[k]
            c = u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)
            out.append(float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))))
        return out

    def key(p):
        return " ".join(_fmt(float(x), d) for x in p)
    # flat triangles: their middle corner onto the long edge, everywhere
    move, flat = {}, set()
    for g, lines in enumerate(groups):
        for n, line in enumerate(lines):
            got = parse(line)
            if not got or len(got[1]) != 3:
                continue
            P = got[1]
            a = angles(P)
            k = int(np.argmax(a))
            if a[k] < straight:
                continue
            flat.add((g, n))
            A, C = P[k - 1], P[(k + 1) % 3]
            t = np.clip((P[k] - A) @ (C - A) / max((C - A) @ (C - A), 1e-12), 0.0, 1.0)
            move.setdefault(key(P[k]), key(A + t * (C - A)))
    out = []
    for g, lines in enumerate(groups):
        res = []
        for n, line in enumerate(lines):
            got = parse(line)
            if not got:
                res.append(line)
                continue
            if (g, n) in flat:
                continue
            t, P = got
            if move:
                pts = [move.get(key(p), key(p)) for p in P]
                if any(a != key(p) for a, p in zip(pts, P)):
                    P = np.array([[float(x) for x in a.split()] for a in pts])
                    if len({*pts}) < len(pts):
                        continue  # two corners became one
                    line = " ".join([t[0], t[1], *pts])
            if len(P) == 4:
                a = angles(P)
                n1, n2 = np.cross(P[1] - P[0], P[3] - P[0]), np.cross(P[3] - P[2], P[1] - P[2])
                m1, m2 = np.cross(P[2] - P[1], P[0] - P[1]), np.cross(P[0] - P[3], P[2] - P[3])

                def bend(x, y):
                    c = x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)
                    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
                nn = n1 + n2
                inward = min(np.cross(P[(k + 1) % 4] - P[k], P[(k + 2) % 4] - P[(k + 1) % 4]) @ nn for k in range(4)) < 0
                if inward or max(a) >= straight or max(bend(n1, n2), bend(m1, m2)) > warp:
                    k = int(np.argmax(a))  # cut from the widest corner: both halves keep their area
                    i = [k, (k + 1) % 4, (k + 2) % 4, (k + 3) % 4]
                    for tri in ((i[0], i[1], i[2]), (i[0], i[2], i[3])):
                        if max(angles(P[list(tri)])) < straight:
                            res.append(" ".join(["3", t[1], *(key(P[j]) for j in tri)]))
                    continue
            res.append(line)
        out.append(res)
    return out


def join_quads(groups: list[list[str]], tol: float = 0.003, min_angle: float = 3.0,
               facets: list | None = None) -> list[list[str]]:
    """groups with pairs of triangles written as one quad where they make one: same colour, same
    group, an edge in common, in one plane (the fourth corner within tol LDU of the first
    triangle's plane) and a convex quad with every corner between min_angle and 180 - min_angle
    degrees (none lying straight between its neighbours). The pairs making the squarest quads go
    first, each triangle into one quad at most; the quad takes the first triangle's place and
    winding. An edge a type 2 or 5 line runs along stays. Other lines are left as they are.
    facets: the part's faces under the print: two triangles that each lie on one flat stretch of
    the part are joined only when the quad does too (releases issue #56: on a surface that turns
    gently two facets are flat within tol, and the quad would lie across the edge between them).
    """
    under = _Facets(facets or [])
    tris, keep_e = [], set()
    for g, lines in enumerate(groups):
        for n, line in enumerate(lines):
            t = line.split()
            if t and t[0] in ("2", "5") and len(t) >= 8:
                keep_e.add(frozenset((tuple(t[2:5]), tuple(t[5:8]))))
            elif t and t[0] == "3" and len(t) == 11:
                tris.append((g, n, t[1], [tuple(t[2 + 3 * k:5 + 3 * k]) for k in range(3)]))
    by_edge: dict = {}
    for i, (g, _, c, pts) in enumerate(tris):
        for k in range(3):
            by_edge.setdefault((g, c, frozenset((pts[k], pts[(k + 1) % 3]))), []).append(i)
    xyz = lambda p: np.array([float(v) for v in p])  # noqa: E731
    lo, hi = np.radians(min_angle), np.radians(180 - min_angle)
    pairs = []
    for (g, c, e), ids in by_edge.items():
        if len(ids) != 2 or e in keep_e:
            continue
        i, j = ids
        a, b, ci = None, None, None
        pi, pj = tris[i][3], tris[j][3]
        for k in range(3):
            if frozenset((pi[k], pi[(k + 1) % 3])) == e:
                a, b, ci = pi[k], pi[(k + 1) % 3], pi[(k + 2) % 3]
        d = next(p for p in pj if p not in e)
        if d in pi:
            continue
        q = [a, d, b, ci]  # i runs a -> b -> c; j runs b -> a -> d: around both, a d b c
        P = np.array([xyz(p) for p in q])
        n0 = _cross3(P[2] - P[0], P[3] - P[0])  # triangle i (a, b, c)'s normal
        L = np.linalg.norm(n0)
        if L < 1e-12 or abs(float((P[1] - P[0]) @ n0)) / L > tol:
            continue
        n0 /= L
        angles, ok = [], True
        for k in range(4):
            u, v = P[k - 1] - P[k], P[(k + 1) % 4] - P[k]
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu < 1e-9 or nv < 1e-9 or float(_cross3(v, u) @ n0) <= 0:  # a reflex or straight corner
                ok = False
                break
            ang = np.arccos(np.clip(u @ v / (nu * nv), -1, 1))
            if not lo < ang < hi:
                ok = False
                break
            angles.append(ang)
        if ok and under.tree is not None and under.one_flat(P[[0, 2, 3]]) and under.one_flat(P[[0, 1, 2]]) \
                and not under.one_flat(P):
            ok = False
        if ok:
            pairs.append((-max(abs(x - np.pi / 2) for x in angles), i, j, q))
    pairs.sort(key=lambda x: -x[0])
    used, quad, gone = set(), {}, set()
    for _, i, j, q in pairs:
        if i in used or j in used:
            continue
        used |= {i, j}
        quad[i] = q
        gone.add(j)
    out = [list(lines) for lines in groups]
    for i, q in quad.items():
        g, n, c, _ = tris[i]
        out[g][n] = f"4 {c} " + " ".join(" ".join(p) for p in q)
    for j in gone:
        g, n, _, _ = tris[j]
        out[g][n] = None
    return [[line for line in lines if line is not None] for lines in out]


def _fold_corners(groups: list[list[str]], tol: float, reach: float | None = None, hair: float = 0.0,
                  facets: list | None = None) -> list[list[str]]:
    """drop_plain_corners (reach None: a corner with one colour all round, into the neighbour
    leaving the widest angles) or merge_close_corners (any corner, into its closest neighbour
    within reach)."""
    faces, key, P, halves = [], {}, [], {}

    def vid(t):
        k = tuple(t)
        if k not in key:
            key[k] = len(P)
            P.append([float(x) for x in t])
        return key[k]
    keep_v, keep_e = set(), set()
    for g, lines in enumerate(groups):
        for n, line in enumerate(lines):
            t = line.split()
            if t and t[0] in ("2", "5") and len(t) >= 8:
                a, b = vid(t[2:5]), vid(t[5:8])
                keep_v |= {a, b}
                keep_e.add(frozenset((a, b)))
            if t and t[0] in ("3", "4") and len(t) == 2 + 3 * int(t[0]):
                ids = [vid(t[2 + 3 * k:5 + 3 * k]) for k in range(int(t[0]))]
                if len(ids) == 4:  # a quad as two triangles, written as it was while both stay as they are
                    faces += [[t[1], ids[:3], g, n], [t[1], [ids[0], ids[2], ids[3]], g, n]]
                    halves[(g, n)] = 2
                else:
                    faces.append([t[1], ids, g, n])
    if not faces:
        return [list(g) for g in groups]
    P = np.asarray(P)
    names = {v: k for k, v in key.items()}
    alive = [True] * len(faces)
    at: dict[int, set[int]] = {}
    for i, f in enumerate(faces):
        for v in f[1]:
            at.setdefault(v, set()).add(i)

    def normal(ids):
        n = _cross3(P[ids[1]] - P[ids[0]], P[ids[2]] - P[ids[0]])
        L = np.linalg.norm(n)
        return n / L if L > 1e-12 else None

    def off(p, ids, n):  # distance of p from the plane of the face on ids
        return abs(float((p - P[ids[0]]) @ n))

    def min_angle(ids):
        a, b, c = (P[i] for i in ids)
        out = np.pi
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            x, y = v - u, w - u
            d = np.linalg.norm(x) * np.linalg.norm(y)
            if d < 1e-18:
                return 0.0
            out = min(out, np.arccos(np.clip(x @ y / d, -1, 1)))
        return out

    # how many of the part's facets each corner lies on (merge_close_corners)
    under = _Facets(facets or [])
    ranks: dict[int, int] = {}

    def rank(w) -> int:
        if w not in ranks:
            ranks[w] = len(under.on(P[w]))
        return ranks[w]

    def one_facet(ids) -> bool:  # the face on these corners lies on one facet of the part
        return under.one_flat([P[w] for w in ids])

    def leaves_its_facet(was, now) -> bool:
        """A face that lay on one facet would lie across two: on a part that turns gently two
        facets are flat within tol, and the face would cover the edge (and the conditional
        line) between them (releases issue #56)."""
        return one_facet(was) and not one_facet(now)

    def may_merge(v, u) -> bool:
        d = float(np.linalg.norm(P[u] - P[v]))
        return d < hair or (0 < rank(v) < rank(u) and d < under.reach_at(P[u], reach))

    def fold(v) -> bool:
        if v in keep_v:
            return False
        inc = [i for i in at.get(v, ()) if alive[i]]
        if len(inc) < 3 or (reach is None and len({faces[i][0] for i in inc}) > 1):
            return False
        round_ = {}
        for i in inc:
            for w in faces[i][1]:
                if w != v:
                    round_[w] = round_.get(w, 0) + 1
        if any(k != 2 for k in round_.values()):
            return False  # an open edge or a pinch: not a closed fan
        if any(frozenset((v, w)) in keep_e for w in round_):
            return False
        old = {i: normal(faces[i][1]) for i in inc}
        if any(n is None for n in old.values()):
            return False
        best, best_u = -1.0, None
        near = round_ if reach is None else [u for u in round_ if may_merge(v, u)]
        for u in near:
            # the corners u and v both reach must be the two beside the edge u-v, or the fold pinches
            both = {w for i in at[u] if alive[i] for w in faces[i][1]} & set(round_)
            if both - {u} != {w for i in inc if u in faces[i][1] for w in faces[i][1]} - {u, v}:
                continue
            # ... and no edge of u's may end up with more than two faces
            if any(len({i for i in at[u] & at[w] if v not in faces[i][1]}
                       | {i for i in at[v] & at[w] if u not in faces[i][1]}) > 2 for w in round_ if w != u):
                continue
            ok, worst = True, np.pi
            for i in inc:
                ids = faces[i][1]
                if u in ids:
                    continue
                if off(P[u], ids, old[i]) > tol:  # u must lie in every plane v's faces are in
                    ok = False
                    break
                new = [u if w == v else w for w in ids]
                n = normal(new)
                if n is None or n @ old[i] < 0.5 or off(P[v], new, n) > tol or leaves_its_facet(ids, new):
                    ok = False
                    break
                worst = min(worst, min_angle(new))
            if not ok or worst <= 1e-4:
                continue
            score = worst if reach is None else -float(np.linalg.norm(P[u] - P[v]))  # the closest one
            if best_u is None or score > best:
                best, best_u = score, u
        if best_u is None:
            return False
        u = best_u
        for i in inc:
            ids = faces[i][1]
            if u in ids:
                alive[i] = False
                for w in ids:
                    at[w].discard(i)
            else:
                faces[i][1] = [u if w == v else w for w in ids]
                faces[i][3] = None
                at[u].add(i)
        at[v] = set()
        return True

    def flip_all() -> int:
        done = 0
        for i in range(len(faces)):
            if not alive[i]:
                continue
            for k in range(3):
                a, b = faces[i][1][k], faces[i][1][(k + 1) % 3]
                if frozenset((a, b)) in keep_e:
                    continue
                j = next((j for j in at[a] & at[b] if j != i and alive[j]), None)
                if j is None or faces[i][3] is not None or faces[j][3] is not None:
                    continue  # only the triangles a fold left: the rest stay as they were written
                if faces[j][0] != faces[i][0] or faces[j][2] != faces[i][2]:
                    continue
                c = next(w for w in faces[i][1] if w not in (a, b))
                d = next(w for w in faces[j][1] if w not in (a, b))
                ni, nj = normal(faces[i][1]), normal(faces[j][1])
                if ni is None or nj is None or off(P[d], faces[i][1], ni) > tol or off(P[c], faces[j][1], nj) > tol:
                    continue
                t1, t2 = [a, d, c], [d, b, c]  # i is (a, b, c) wound: the flipped pair keeps that winding
                n1, n2 = normal(t1), normal(t2)
                if n1 is None or n2 is None or n1 @ ni < 0.5 or n2 @ ni < 0.5:
                    continue
                if min(min_angle(t1), min_angle(t2)) <= min(min_angle(faces[i][1]), min_angle(faces[j][1])) + 1e-3:
                    continue
                if at[c] & at[d]:
                    continue  # c-d is an edge already: the flip would give it a third face
                if one_facet(faces[i][1]) and one_facet(faces[j][1]) and not (one_facet(t1) and one_facet(t2)):
                    continue  # the flipped edge would cross from one facet of the part into the next
                for q, ids in ((i, t1), (j, t2)):
                    for w in faces[q][1]:
                        at[w].discard(q)
                    faces[q][1], faces[q][3] = ids, None
                    for w in ids:
                        at[w].add(q)
                done += 1
                break
        return done
    order = range(len(P))
    if reach is not None:  # the closest pairs first
        gap = np.full(len(P), np.inf)
        for f in faces:
            for a, b in zip(f[1], f[1][1:] + f[1][:1]):
                d = float(np.linalg.norm(P[a] - P[b]))
                gap[a], gap[b] = min(gap[a], d), min(gap[b], d)
        order = [int(v) for v in np.argsort(gap) if gap[v] < reach]
    for _ in range(8):
        n = sum(fold(v) for v in order)
        n += flip_all()
        if not n:
            break
    out = [[] for _ in groups]
    for g, lines in enumerate(groups):
        mine = {}
        for i, f in enumerate(faces):
            if alive[i] and f[2] == g:
                mine.setdefault(f[3], []).append(f)
        for n, line in enumerate(lines):
            t = line.split()
            if t and t[0] in ("3", "4") and len(t) == 2 + 3 * int(t[0]):
                left = mine.get(n, [])
                if len(left) == halves.get((g, n), 1):
                    out[g].append(line)
                else:  # half a quad changed: the other half as a triangle
                    out[g] += [f"3 {f[0]} " + " ".join(" ".join(names[w]) for w in f[1]) for f in left]
                continue
            out[g].append(line)
        for f in mine.get(None, []):
            out[g].append(f"3 {f[0]} " + " ".join(" ".join(names[w]) for w in f[1]))
    return out


@dataclass(frozen=True)
class EdgeAngles:
    """Edger2's angles (degrees) between the two faces at an edge (its -af, -ac, -ae): up to flat
    no line, up to cond a conditional line, past edge an edge line, and both in between when
    cond < edge. open: an edge line on an edge with one face too. weld (LDU): corners closer
    than this are one."""
    flat: float = 0.1
    cond: float = 60.0
    edge: float = 60.0
    open: bool = False
    weld: float = 0.001

    @classmethod
    def of(cls, d: dict | None) -> "EdgeAngles":
        """From a request's {"flat", "cond", "edge", "open"} (missing or bad values: the defaults)."""
        d, base, kw = d or {}, cls(), {}
        for k in ("flat", "cond", "edge"):
            try:
                kw[k] = min(max(float(d.get(k, getattr(base, k))), 0.0), 180.0)
            except (TypeError, ValueError):
                pass
        return replace(base, **kw, open=bool(d.get("open", base.open)))


def edge_lines(groups: list[list[str]], angles: EdgeAngles | None = None,
               digits: int | None = None) -> list[list[str]]:
    """The type 2 and type 5 lines the faces in groups need, as Edger2 (Philo) adds them: for
    each group, the lines of the edges whose first face is in it (releases issue #43).

    Faces meeting at an edge are measured by the angle between their normals (see EdgeAngles).
    Where both faces run the edge in opposite directions (wound alike) the angle is the whole
    one, 0 to 180, so a sharp wedge gets an edge line; otherwise it is folded to 0 to 90 as
    Edger2 does without BFC. An edge of more than two faces gets an edge line. A conditional
    line's control points are each face's corner farthest from the edge. Edges that already
    have a type 2 or 5 line get nothing more.
    """
    a = angles or EdgeAngles()
    digits = resolve_digits(digits)
    polys, owner, present_raw = [], [], []
    for g, lines in enumerate(groups):
        for line in lines:
            t = line.split()
            if t and t[0] in ("3", "4") and len(t) == 2 + 3 * int(t[0]):
                polys.append(np.array(t[2:], float).reshape(-1, 3))
                owner.append(g)
            elif t and t[0] in ("2", "5") and len(t) >= 8:
                present_raw.append(np.array(t[2:8], float).reshape(2, 3))
    out = [[] for _ in groups]
    if not polys:
        return out
    # corners closer than weld are one (Edger2's equal distance)
    pts = np.concatenate(polys + present_raw)
    from scipy.spatial import cKDTree
    parent = np.arange(len(pts))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(pts).query_pairs(max(a.weld, 1e-9)):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    vid = np.array([find(i) for i in range(len(pts))])
    ids, k = [], 0
    for p in polys:
        ids.append(vid[k:k + len(p)].tolist())
        k += len(p)
    present = set()
    for _ in present_raw:
        present.add(frozenset((vid[k], vid[k + 1])))
        k += 2
    normals = []
    for p in polys:  # Newell's method: robust for quads that are not quite planar
        q = np.roll(p, -1, axis=0)
        n = np.array([((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])).sum(),
                      ((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])).sum(),
                      ((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])).sum()])
        normals.append(n / (np.linalg.norm(n) or 1.0))
    edges: dict = {}
    for f, vs in enumerate(ids):
        for i in range(len(vs)):
            u, v = vs[i], vs[(i + 1) % len(vs)]
            if u != v:
                edges.setdefault(frozenset((u, v)), []).append((f, u, v))
    fmt = lambda P: " ".join(_fmt(x, digits) for x in P)
    for key, uses in edges.items():
        if key in present or len(key) < 2:
            continue
        u, v = uses[0][1], uses[0][2]
        A, B = pts[u], pts[v]
        g = min(owner[f] for f, *_ in uses)
        if len(uses) == 1:
            if a.open:
                out[g].append(f"2 24 {fmt(A)} {fmt(B)}")
            continue
        if len(uses) > 2:
            out[g].append(f"2 24 {fmt(A)} {fmt(B)}")
            continue
        (f1, u1, _), (f2, u2, _) = uses
        ang = float(np.degrees(np.arccos(np.clip(normals[f1] @ normals[f2], -1.0, 1.0))))
        if u1 == u2:  # wound against each other: no telling which side is out
            ang = min(ang, 180.0 - ang)
        if ang <= a.flat:
            continue
        if ang <= max(a.cond, a.edge):  # Edger2: a conditional line up to ae ...
            ctrl = []
            for f in (f1, f2):
                d = np.linalg.norm(np.cross(polys[f] - A, B - A), axis=1)
                ctrl.append(polys[f][int(d.argmax())])
            out[g].append(f"5 24 {fmt(A)} {fmt(B)} {fmt(ctrl[0])} {fmt(ctrl[1])}")
        if ang > a.cond:  # ... and an edge line past ac
            out[g].append(f"2 24 {fmt(A)} {fmt(B)}")
    return out


def mesh_check(lines: list[str], near: float = 0.05, weld: float = 0.001) -> dict:
    """What an LDraw author checks before sending a part in (releases issue #43), on flattened
    lines: open edges (one face), edges of more than two faces, T-junctions (a corner inside
    another face's edge), corners closer than near LDU but not one, and the edge and
    conditional lines there are. {"open_edges", "over_edges", "tjunctions", "close_corners",
    "edge_lines", "cond_lines", "faces"}."""
    from scipy.spatial import cKDTree
    polys = []
    n2 = n5 = 0
    for line in lines:
        t = line.split()
        if t and t[0] in ("3", "4") and len(t) == 2 + 3 * int(t[0]):
            polys.append(np.array(t[2:], float).reshape(-1, 3))
        n2 += bool(t) and t[0] == "2"
        n5 += bool(t) and t[0] == "5"
    out = {"open_edges": 0, "over_edges": 0, "tjunctions": 0, "close_corners": 0,
           "edge_lines": n2, "cond_lines": n5, "faces": len(polys)}
    if not polys:
        return out
    pts = np.concatenate(polys)
    tree = cKDTree(pts)
    parent = np.arange(len(pts))
    for i, j in tree.query_pairs(weld):
        a, b = parent[i], parent[j]
        while parent[a] != a:
            a = parent[a]
        while parent[b] != b:
            b = parent[b]
        if a != b:
            parent[max(a, b)] = min(a, b)
    for i in range(len(parent)):
        r = i
        while parent[r] != r:
            r = parent[r]
        parent[i] = r
    uniq = np.unique(parent)
    P = pts[uniq]
    out["close_corners"] = len(cKDTree(P).query_pairs(near)) if len(P) > 1 else 0
    edges: dict = {}
    k = 0
    for p in polys:
        vs = parent[k:k + len(p)].tolist()
        k += len(p)
        for i in range(len(vs)):
            u, v = vs[i], vs[(i + 1) % len(vs)]
            if u != v:
                edges[frozenset((u, v))] = edges.get(frozenset((u, v)), 0) + 1
    out["open_edges"] = sum(1 for c in edges.values() if c == 1)
    out["over_edges"] = sum(1 for c in edges.values() if c > 2)
    # a corner lying inside an edge, off both its ends
    ptree = cKDTree(P)
    index = {int(u): i for i, u in enumerate(uniq)}
    tj = set()
    for key in edges:
        u, v = (pts[x] for x in key)
        d = v - u
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            continue
        for j in ptree.query_ball_point((u + v) / 2, L / 2 + weld):
            if j in (index[x] for x in key):
                continue
            s = float((P[j] - u) @ d) / (L * L)
            if weld < s * L < L - weld and np.linalg.norm(u + s * d - P[j]) < weld * 2:
                tj.add(j)
    out["tjunctions"] = len(tj)
    return out


def conditional_lines(lines: list[str], *, max_angle: float = 50.0, min_angle: float = 0.5,
                      digits: int | None = None) -> list[str]:
    """Type 5 lines on the edges where two printed faces meet at a shallow angle.

    That is where a print follows a curved surface (the facets of a head's
    cylinder, a leg's rounded side): LDView and the 3D view shade smoothly
    across these edges and draw them as outlines, like the official patterns.
    Coplanar neighbours get none, and neither do sharper corners (over
    max_angle), which are real edges. Faces share exact edge vertices, so
    edges match on the written (rounded) coordinates.
    """
    digits = resolve_digits(digits)
    polys = []
    for line in lines:
        t = line.split()
        if t and t[0] in ("3", "4") and len(t) == 2 + 3 * int(t[0]):
            polys.append(np.array(t[2:], float).reshape(-1, 3))
    normals = []
    for p in polys:  # Newell's method: robust for quads that are not quite planar
        q = np.roll(p, -1, axis=0)
        n = np.array([((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])).sum(),
                      ((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])).sum(),
                      ((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])).sum()])
        normals.append(n / (np.linalg.norm(n) or 1.0))
    edges: dict = {}
    for i, p in enumerate(polys):
        keys = [tuple(v) for v in p]
        for k in range(len(p)):
            a, b = keys[k], keys[(k + 1) % len(p)]
            if a != b:
                edges.setdefault((min(a, b), max(a, b)), []).append(i)
    lo, hi = np.cos(np.radians(min_angle)), np.cos(np.radians(max_angle))
    out = []
    for (a, b), faces in edges.items():
        if len(faces) != 2:
            continue
        i, j = faces
        d = abs(float(normals[i] @ normals[j]))  # either winding: the angle between the surfaces
        if d > lo or d < hi:
            continue
        A, B = np.array(a), np.array(b)
        ctrl = []
        for f in (i, j):  # the face's corner farthest from the edge
            dist = np.linalg.norm(np.cross(polys[f] - A, B - A), axis=1)
            ctrl.append(polys[f][int(dist.argmax())])
        out.append("5 24 " + " ".join(_fmt(v, digits) for pt in (A, B, *ctrl) for v in pt))
    return out


def part_text(groups: list[tuple[str, list[str]]], *, title: str = "", name: str = "", author: str = "",
              base_lines: list[str] | None = None, cond_lines: bool = False,
              meta: list[str] | None = None, header: PartHeader | None = None,
              texmap: "Texmap | list[Texmap] | None" = None) -> tuple[str, int]:
    """A part's .dat text from (comment, face lines) groups plus base lines, and its face count.

    texmap: the print as a texture (LDraw's TEXMAP extension) with the groups as its fallback: a
    program that shows textures draws texmap.lines with the picture on them, any other the faces.
    Several (a print on more than one flat face: one block per face, see cell_texmaps): the
    last one's fallback is all the groups, the ones before it have none.

    cond_lines adds type 5 lines where the printed faces follow a curve (see conditional_lines).
    header: the header fields; title, name and author fill the ones it leaves empty.
    meta: generated header lines (!CATEGORY, !KEYWORDS, !HELP), merged into the header.
    """
    h = header or PartHeader()
    h = replace(h, title=h.title or title, name=h.name or name, author=h.author or author).merged(meta)
    lines = h.lines()
    if base_lines:
        lines += [ccw_line(l) for l in base_lines] + [""]
    n = 0
    maps = [] if texmap is None else list(texmap) if isinstance(texmap, (list, tuple)) else [texmap]
    for m in maps[:-1]:
        lines += m.start() + ["0 !TEXMAP END", ""]
    if maps:
        lines += maps[-1].start() + ["0 !TEXMAP FALLBACK"]
    for comment, fl in groups:
        lines += [f"0 // {comment}"] + [ccw_line(l) for l in fl] + [""]
        n += len(fl)
    if maps:
        while lines and lines[-1] == "":
            lines.pop()
        lines += ["0 !TEXMAP END", ""]
    cond = conditional_lines([l for _, fl in groups for l in fl]) if cond_lines else []
    if cond:
        lines += ["0 // Conditional lines where the print follows a curve"] + cond + [""]
    return "\n".join(lines).rstrip("\n") + "\n", n  # no empty line at the end (a part checker's warning)


@dataclass
class Texmap:
    """A print as a texture on flat faces (LDraw's TEXMAP language extension, PLANAR).

    points: where the picture's top left, top right and bottom left corners are, in LDraw
    coordinates (3 x 3). lines: the type 3/4 lines the picture is shown on, wound like every
    face here (clockwise seen from the front; written turned round). png: the picture's file
    name, looked for in the textures folder beside the part."""
    png: str
    points: np.ndarray
    lines: list[str]
    digits: int | None = None

    def start(self) -> list[str]:
        d = resolve_digits(self.digits)
        at = " ".join(_fmt(v, d) for p in np.asarray(self.points, float) for v in p)
        name = f'"{self.png}"' if " " in self.png else self.png
        return [f"0 !TEXMAP START PLANAR {at} {name}"] + [f"0 !: {ccw_line(l)}" for l in self.lines]


def planar_points(origin, across, down) -> np.ndarray:
    """The three points of a PLANAR TEXMAP for a picture laid on a plane by any straight map:
    its top left corner at origin, its top right at origin + across, its bottom left at
    origin + down. PLANAR measures u along the first point to the second and v along the first
    to the third, each on its own, so the corners themselves are the three points only when
    across and down are square to each other; for a skewed map the points are moved so that
    every place on the plane still gets the picture's own (u, v)."""
    o, A, B = (np.asarray(x, float) for x in (origin, across, down))
    aa, bb, ab = float(A @ A), float(B @ B), float(A @ B)
    det = aa * bb - ab * ab
    if det <= 1e-12 * max(aa * bb, 1e-300):
        raise ValueError("the picture's sides are along one line")
    gu, gv = (A * bb - B * ab) / det, (B * aa - A * ab) / det  # u = (P - o) . gu, v = (P - o) . gv
    return np.array([o, o + gu / float(gu @ gu), o + gv / float(gv @ gv)])


def cell_texmaps(cells, png: str, size: tuple[float, float], *, tol: float = 0.02,
                 digits: int | None = None) -> list[Texmap]:
    """A print on a surface's flat faces as textures: one PLANAR block for the cells that share
    a plane and a map (surfaces.Cell; size: the frame the cells' px are in, which the picture
    fills). A cell joins a block when the block's map puts its corners within tol LDU of where
    its own does, so a flat face cut into several cells is one block. A cell mapped in pieces
    (Cell.pieces) takes the straight map nearest to them all: the picture is then off its faces
    by what the pieces differ, the textured faces themselves are where the cell puts them.
    Cells too thin to carry a picture are left out."""
    from shapely.geometry import Polygon
    from .mesh import _triangulate_polygon
    W, H = float(size[0]), float(size[1])
    blocks: list[dict] = []
    for ci, c in enumerate(cells):
        ring = np.asarray(c.poly, float)
        if len(ring) < 3:
            continue
        hom = np.c_[ring, np.ones(len(ring))]
        at = c.points(ring)
        for b in blocks:
            if float(np.abs(hom @ b["M"].T - at).max()) <= tol:
                break
        else:
            M = np.asarray(c.affine, float)
            if c.pieces:  # the straight map nearest to every piece's own
                px = np.concatenate([np.asarray(q, float) for q, _ in c.pieces])
                xyz = np.concatenate([np.c_[np.asarray(q, float), np.ones(len(q))] @ np.asarray(A, float).T
                                      for q, A in c.pieces])
                M = np.linalg.lstsq(np.c_[px, np.ones(len(px))], xyz, rcond=None)[0].T
            try:
                pts = planar_points(M[:, 2], M[:, 0] * W, M[:, 1] * H)
            except ValueError:
                continue
            b = {"M": M, "points": pts, "faces": []}
            blocks.append(b)
        shape = Polygon(ring)
        shape = shape if shape.is_valid else shape.buffer(0)
        for g in getattr(shape, "geoms", [shape]):
            if g.is_empty or g.geom_type != "Polygon":
                continue
            for t in _triangulate_polygon(g):
                t = np.asarray(t, float)
                x, y = t[:, 0], t[:, 1]
                turn = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
                if abs(turn) > 1e-9:  # positive shoelace area in px, as the print's own faces
                    b["faces"].append((16, t if turn > 0 else t[::-1], ci))
    return [Texmap(png, b["points"], face_lines(b["faces"], lambda p, c: cells[c].map(p), digits=digits), digits)
            for b in blocks if b["faces"]]


def read_texmaps(text: str) -> list[dict]:
    """The planar TEXMAP blocks of a part's text: [{png, tris (n, 3, 3), uvs (n, 3, 2)}], the
    faces written straight into the block (its "0 !:" type 3/4 lines) as triangles, each corner
    with where it is in the picture (u to the right, v down, 0 to 1)."""
    out, cur = [], None
    for line in text.splitlines():
        t = line.split()
        if t[:4] == ["0", "!TEXMAP", "START", "PLANAR"] and len(t) >= 14:
            try:
                p = np.array(t[4:13], float).reshape(3, 3)
            except ValueError:
                continue
            cur = {"png": " ".join(t[13:]).split(" GLOSSMAP")[0].strip('"'), "p": p, "tris": []}
            out.append(cur)
        elif t[:2] == ["0", "!TEXMAP"]:
            cur = None  # FALLBACK or END: nothing textured after it
        elif cur is not None and t[:2] == ["0", "!:"] and len(t) > 3 and t[2] in ("3", "4") \
                and len(t) == 4 + 3 * int(t[2]):
            q = np.array(t[4:], float).reshape(-1, 3)
            cur["tris"] += [q[[0, 1, 2]]] + ([q[[0, 2, 3]]] if len(q) == 4 else [])
    done = []
    for c in out:
        if not c["tris"]:
            continue
        tris, (p1, p2, p3) = np.array(c["tris"]), c["p"]
        a, b = p2 - p1, p3 - p1
        uvs = np.stack([(tris - p1) @ a / (a @ a), (tris - p1) @ b / (b @ b)], -1)
        done.append({"png": c["png"], "tris": tris, "uvs": uvs})
    return done


def write_part(path: str, groups: list[tuple[str, list[str]]], **kw) -> int:
    """Write a part (see part_text); returns the number of pattern faces."""
    text, n = part_text(groups, **kw)
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write(text)
    return n


def flat_part_groups(faces, placement: FacePlacement, img_w: float, img_h: float, *,
                     main_color: int | None = None, base_subfile: str | None = None, digits: int | None = None,
                     prims=None):
    """(groups, base lines) for a flat part, as write_part/part_text take them."""
    fl = face_lines(faces, lambda p, _c: placement.map(p, img_w, img_h), main_color=main_color, digits=digits,
                    prims=prims)
    base = [f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 {base_subfile}"] if base_subfile else None
    return [("Pattern", fl)], base


def write_dat(path: str, faces, placement: FacePlacement, img_w: float, img_h: float, *,
              title: str, name: str, author: str = "", main_color: int | None = None,
              base_subfile: str | None = None, digits: int | None = None, prims=None) -> int:
    groups, base = flat_part_groups(faces, placement, img_w, img_h, main_color=main_color,
                                    base_subfile=base_subfile, digits=digits, prims=prims)
    return write_part(path, groups, title=title, name=name, author=author, base_lines=base)
