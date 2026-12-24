"""LEGO geometry dumps (GeomDump/OBJ/<design>.obj) with decoration UVs.

Each OBJ holds the plain part as object "Shell" plus one object per
decoration face, named like the textures (VME_11003626_2DP_Front_1), whose
UVs say exactly where each texture pixel lands on the part. Coordinates are
metres with Y up and the front at +Z; LDraw is 0.4 mm units, -Y up, front -Z.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config, progress
from .ldraw_lib import flatten_part

# The configured folder at import time (tests and bench use it); code reads config at call time.
DEFAULT_GEOMDUMP = config.geomdump_dir()
LDU_PER_M = 2500.0
AXES = np.diag([1.0, -1.0, -1.0])  # LDD (x, y up, z front) -> LDraw (x, y down, z back)


@dataclass
class FaceMesh:
    tris: np.ndarray  # (n, 3, 3) LDraw coords (after fit_to_ldraw)
    uvs: np.ndarray   # (n, 3, 2) OBJ uv, v up
    uvs1: np.ndarray | None = None  # (n, 3, 2) the second UV set (Builder app OBJs, "#vt1"), None when none

    def moved(self, tris: np.ndarray, reverse: bool = False) -> "FaceMesh":
        """The same mesh with other corners; reverse: each triangle's corners reversed, UVs with them."""
        r = (lambda a: a[:, ::-1]) if reverse else (lambda a: a)
        return FaceMesh(tris, r(self.uvs), None if self.uvs1 is None else r(self.uvs1))


UV1 = "@uv1"  # on an object name in a part spec's faces ("Shell@uv1"): the print is on its second UV set


def object_name(key: str) -> str:
    """The OBJ object a faces entry names: "Shell@uv1" -> "Shell"."""
    return key.removesuffix(UV1)


@lru_cache(maxsize=64)
def load_obj(path: str) -> dict[str, FaceMesh]:
    """{object: its triangles and UVs}; a Builder app OBJ's second UV set ("#vt1" lines, one per
    "vt" line of the object) comes as uvs1. An older Builder app OBJ is written again first."""
    from .builder_app import upgrade_obj
    upgrade_obj(path)
    v, vt, vt1, objs, cur, n1 = [], [], {}, {}, "default", 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "v":
                v.append([float(x) for x in t[1:4]])
            elif t[0] == "vt":
                vt.append([float(x) for x in t[1:3]])
            elif t[0] == "#vt1":  # the n1-th of the object's vt lines, which came just before
                vt1[n1] = [float(x) for x in t[1:3]]
                n1 += 1
            elif t[0] in ("o", "g") and len(t) > 1:  # LDD's exports (assimp) name groups, not objects
                cur = line.split(None, 1)[1].strip()
                n1 = len(vt)
            elif t[0] == "f":
                idx = [(int(c.split("/")[0]) - 1, int(c.split("/")[1]) - 1 if "/" in c and c.split("/")[1] else -1)
                       for c in t[1:]]
                for k in range(1, len(idx) - 1):  # fan-triangulate polygons
                    objs.setdefault(cur, []).append((idx[0], idx[k], idx[k + 1]))
    v, vt = np.array(v), np.array(vt) if vt else np.zeros((1, 2))
    second = np.full_like(vt, np.nan)
    for i, uv in vt1.items():
        if i < len(second):
            second[i] = uv
    out = {}
    for name, fs in objs.items():
        a = np.array(fs)  # (n, 3, 2)
        uvs1 = second[a[:, :, 1]] if vt1 else None
        out[name] = FaceMesh(v[a[:, :, 0]] @ AXES.T * LDU_PER_M, vt[a[:, :, 1]],
                             None if uvs1 is None or np.isnan(uvs1).any() else uvs1)
    return out


def joined(objs: dict[str, FaceMesh], obj: str) -> FaceMesh:
    """The object `obj`, or several named with "+": a print laid out over more than one
    object's UVs (arms: Exp_ColorChange_1+Shell share one atlas).
    The UVs are each object's first set, or its second for a name ending in "@uv1".
    """
    ms = [(objs[object_name(k)], k.endswith(UV1)) for k in obj.split("+")]
    uvs = [m.uvs1 if second and m.uvs1 is not None else m.uvs for m, second in ms]
    return FaceMesh(np.concatenate([m.tris for m, _ in ms]), np.concatenate(uvs))


# Where an original-geometry OBJ can come from, in the order obj_path takes them:
# the folder in the settings first, so a file of the user's own always wins.
SOURCES = {"geomdump": "Bundled with the app", "builder": "Builder app", "ldd": "LDD"}


def obj_roots(root: str | None = None) -> list[tuple[str, str]]:
    """(source, GeomDump folder) of every place an OBJ is looked for, best first."""
    return [("geomdump", root or config.geomdump_dir()),
            ("builder", os.path.join(config.builder_dir(), "GeomDump")),
            ("ldd", os.path.join(config.ldd_out_dir(), "GeomDump")),
            # fetched before downloads had a folder of their own (config.old_download_dirs)
            *(("builder", os.path.join(d, "GeomDump")) for d in config.old_download_dirs("builder-app")),
            *(("ldd", os.path.join(d, "GeomDump")) for d in config.old_download_dirs("ldd"))]


def obj_path(design: str, root: str | None = None) -> str | None:
    """The design's OBJ in the GeomDump folder, else one fetched from the Builder app or imported from LDD."""
    for _, r in obj_roots(root):
        p = os.path.join(r, "OBJ", f"{design}.obj") if r else ""
        if p and os.path.isfile(p):
            return p
    return None


def obj_sources(root: str | None = None) -> dict[str, tuple[str, str]]:
    """{stem: (source, path)} of every OBJ in those folders, resolved as obj_path resolves it:
    a stem in more than one folder is listed once, from the folder obj_path would take."""
    out: dict[str, tuple[str, str]] = {}
    for source, r in obj_roots(root):
        folder = os.path.join(r, "OBJ") if r else ""
        try:
            names = os.listdir(folder)
        except OSError:  # a folder that is not set or not there yet
            continue
        for fn in names:
            if fn.lower().endswith(".obj"):
                out.setdefault(fn[:-4], (source, os.path.join(folder, fn)))
    return dict(sorted(out.items()))


def part_mesh(design: str, ldraw_part: str, root: str | None = None, search: bool = False,
              tilt_x: float = 0.0, mirror_x: bool = False, turn: tuple = (0, 0, 0)) -> tuple[dict[str, FaceMesh], float]:
    return _part_mesh(design, ldraw_part, root or config.geomdump_dir(), search, tilt_x, mirror_x, tuple(turn))


def part_fit(design: str, ldraw_part: str, root: str | None = None,
             search: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """(R, t, residual LDU) of the fit part_mesh makes: a point of the OBJ as load_obj reads
    it (LDU, LDraw axes) lands on the LDraw part at p @ R.T + t."""
    _, R, t, res = _fit(design, ldraw_part, root or config.geomdump_dir(), search, 0.0, False, (0, 0, 0))
    return R, t, res


_ALIGNED: set = set()  # part_mesh calls made, for the progress bar's guess of what is left


def aligned(design: str, ldraw_part: str, root: str | None = None, search: bool = False,
            tilt_x: float = 0.0, mirror_x: bool = False, turn: tuple = (0, 0, 0)) -> bool:
    """Whether part_mesh has (most likely: the cache may have dropped it) this fit at hand."""
    return (design, ldraw_part, root or config.geomdump_dir(), search, tilt_x, mirror_x, tuple(turn)) in _ALIGNED


@lru_cache(maxsize=64)
def _part_mesh(design: str, ldraw_part: str, root: str, search: bool,
               tilt_x: float, mirror_x: bool, turn: tuple) -> tuple[dict[str, FaceMesh], float]:
    _ALIGNED.add((design, ldraw_part, root, search, tilt_x, mirror_x, turn))
    objs, R, t, res = _fit(design, ldraw_part, root, search, tilt_x, mirror_x, turn)
    return {k: m.moved(m.tris @ R.T + t) for k, m in objs.items()}, res


@lru_cache(maxsize=64)
def _fit(design: str, ldraw_part: str, root: str, search: bool,
         tilt_x: float, mirror_x: bool, turn: tuple) -> tuple[dict[str, FaceMesh], np.ndarray, np.ndarray, float]:
    """The OBJ's objects (posed) and the fit moving them into the LDraw part's frame:
    (objects, R, t, residual LDU), p -> p @ R.T + t.

    The dump and LDraw share scale and axes; usually only the origin differs.
    The offset is found by translation-only ICP against the LDraw surface
    (robust to geometry one model has and the other lacks, e.g. the dump's
    torso has more neck), started with the bounding boxes centred. When that
    fits badly, other starts (bounding-box corners lined up, and the part a
    quarter turn round about Y, as a few LDraw parts are) are searched;
    `search` takes the best of those regardless.
    """
    objs, shell, target, ld = _prepared(design, ldraw_part, root, tilt_x, mirror_x, turn)
    # Bounding-box centres lined up, then ICP.
    sample = shell[:: max(1, len(shell) // 600)]
    with progress.share(0.0, 0.1):
        t = _slid(sample, target, shell, ld)
        res = _residual(sample, target, t)
    R = np.eye(3)
    if res > 0.5 or search:
        with progress.share(0.1, 1.0, f"Trying other ways to line it up with {ldraw_part}"):
            res2, R2, t2 = _searched(design, ldraw_part, root, tilt_x, mirror_x, turn)
        if res2 < 0.7 * res or search:
            res, R, t = res2, R2, _on_box(shell @ R2.T, ld, t2)
    elif not any(turn):
        # A part alike front and back but for one wall (a panel, 35323) fits the wrong way round
        # with the same median: most of its corners match either way. Its faces tell: where a
        # good share of their area lies off the LDraw part, a turn about Y that puts them on it wins.
        # So does one that takes in what sticks far out of it: a tile round at one end (5520, issue
        # #83) lies mostly on the part either way, its underside off it either way, but turned
        # wrong its square corners stand out where the LDraw part is round.
        tris = shell.reshape(-1, 3, 3)
        off = _off_share(tris, target, R, t)
        if off > OFF_SHARE:
            out = _out_share(tris, target, R, t)
            for q in (2, 1, 3):
                Rq = quarter_turns((0, q, 0))
                pts = sample @ Rq.T
                tq = _slid(pts, target, shell @ Rq.T, ld)
                rq = _residual(pts, target, tq)
                oq = _off_share(tris, target, Rq, tq)
                if rq > res + 0.1:
                    continue
                uq = _out_share(tris, target, Rq, tq) if out > OUT_SHARE and oq < off else out
                if oq < 0.5 * off or uq < 0.25 * out:
                    res, R, t, off, out = rq, Rq, tq, oq, uq
    if not any(turn):
        # LDraw has many Technic parts (beams, panels) lying along another axis than LEGO's: no
        # turn about Y puts those on each other. Where the fit so far is poor, every way of
        # standing the part on its axes is tried, among those whose box is the LDraw part's.
        tris = shell.reshape(-1, 3, 3)
        off = _off_share(tris, target, R, t)
        if res > 0.5 or off > OFF_SHARE:
            best = _stood(sample, tris, target, ld)
            # taken only when it puts the part's faces on the LDraw part: a turn that fits by the
            # corners with a third of the faces off it (2457, a handed panel) is no fit
            if best is not None and best[1] <= OFF_SHARE and (
                    best[1] < 0.5 * off or (best[1] <= off and best[0] < 0.7 * res)):
                res, _, R, t = best
    # what is told of the fit, not what chose it: the choices above are made by one measure
    return objs, R, t, min(float(res), _lies_off(sample @ R.T, target, shell @ R.T, t))


OFF_SHARE = 0.1  # of the original mesh's area off the LDraw part before turned fits are tried
OFF_DIST = 1.0   # LDU: a face's middle this far from the LDraw part is off it
OUT_SHARE = 0.02  # of the original mesh's surface far out of the LDraw part before a turn is taken for it
OUT_DIST = 2.0   # LDU: this far from the LDraw part is far out: more than the two models' details differ
BOX_SLACK = 6.0  # LDU: how much a turned part's box may differ from the LDraw part's, per axis


@lru_cache(maxsize=1)
def axis_turns() -> tuple:
    """The 24 ways of standing a part on its axes: every rotation by quarter turns."""
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = np.zeros((3, 3))
            for i, (j, sg) in enumerate(zip(perm, signs)):
                R[i, j] = sg
            if np.linalg.det(R) > 0:
                out.append(R)
    return tuple(out)


def _stood(sample: np.ndarray, tris: np.ndarray, target: FaceMesh, ld: np.ndarray):
    """(residual, share off, R, t) of the best fit over axis_turns, None when no turn gives the
    part the LDraw part's box. The best is the one with the least of the mesh off the LDraw
    part (_off_share, in steps of 0.05), then the least residual: a part alike on two sides
    fits either way by its corners, and only its faces tell."""
    size = np.ptp(ld, axis=0)
    best = None
    for R in axis_turns():
        pts = sample @ R.T
        if np.abs(np.ptp(pts, axis=0) - size).max() > BOX_SLACK:
            continue
        t = _slid(pts, target, tris.reshape(-1, 3) @ R.T, ld)
        got = (_residual(pts, target, t), _off_share(tris, target, R, t), R, t)
        if best is None or (round(got[1] / 0.05), got[0]) < (round(best[1] / 0.05), best[0]):
            best = got
    return best


def _off_share(tris: np.ndarray, target: FaceMesh, R: np.ndarray, t: np.ndarray) -> float:
    """The share of the triangles' area whose middle, placed at p @ R.T + t, lies off the target."""
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    if not area.sum():
        return 0.0
    c = tris.mean(1) @ R.T + t
    return float(area[np.linalg.norm(_closest_points(c, target) - c, axis=1) > OFF_DIST].sum() / area.sum())


def _out_share(tris: np.ndarray, target: FaceMesh, R: np.ndarray, t: np.ndarray, n: int = 1500) -> float:
    """The share of the triangles' surface, placed at p @ R.T + t, that is more than OUT_DIST from the
    target: told from n points spread evenly over it, as a big triangle's middle says nothing of
    its corners (_off_share)."""
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    if not area.sum():
        return 0.0
    k = np.arange(n)
    T = tris[np.minimum(np.searchsorted(np.cumsum(area) / area.sum(), (k + 0.5) / n), len(tris) - 1)]
    u, v = (k * 0.754877666) % 1, (k * 0.569840291) % 1  # an even spread over the unit square
    far = u + v > 1
    u[far], v[far] = 1 - u[far], 1 - v[far]
    p = (T[:, 0] + u[:, None] * (T[:, 1] - T[:, 0]) + v[:, None] * (T[:, 2] - T[:, 0])) @ R.T + t
    return float((np.linalg.norm(_closest_points(p, target) - p, axis=1) > OUT_DIST).mean())


@lru_cache(maxsize=16)
def _searched(design: str, ldraw_part: str, root: str, tilt_x: float, mirror_x: bool, turn: tuple):
    """_search's answer, once: a bad default fit and the search asked for by name run the same one."""
    _ALIGNED.add((design, ldraw_part, root, True, tilt_x, mirror_x, turn))
    _, shell, target, ld = _prepared(design, ldraw_part, root, tilt_x, mirror_x, turn)
    return _search(shell[:: max(1, len(shell) // 400)], target, ld)


@lru_cache(maxsize=16)
def quarter_turns(turn) -> np.ndarray:
    """The rotation of turn = (x, y, z) quarter turns, about X first, then Y, then Z."""
    R = np.eye(3)
    for axis, n in enumerate(turn):
        a = np.pi / 2 * (int(n) % 4)
        c, s_ = round(np.cos(a)), round(np.sin(a))
        i, j = [k for k in range(3) if k != axis]
        Q = np.eye(3)
        Q[i, i], Q[i, j], Q[j, i], Q[j, j] = c, -s_, s_, c
        R = Q @ R
    return R


def _prepared(design: str, ldraw_part: str, root: str, tilt_x: float, mirror_x: bool, turn: tuple = (0, 0, 0)):
    """(the OBJ's objects posed, its plain part's points, the LDraw part to fit to, its points).
    turn: quarter turns about X, Y, Z (quarter_turns), the user's, for an OBJ modelled facing
    another way than the LDraw part where the fit can't tell (a ball joint, 32474)."""
    path = obj_path(design, root)
    if path is None:
        raise FileNotFoundError(f"no GeomDump OBJ for design {design}")
    objs = load_obj(path)
    if mirror_x:  # the other hand of a mirrored pair; reversed corners keep the triangles facing out
        objs = {k: m.moved(m.tris[:, ::-1] * [-1, 1, 1], reverse=True) for k, m in objs.items()}
    if tilt_x:  # posed differently from LDraw, e.g. arms: LEGO's is raised 40 degrees about the shoulder
        a = np.radians(tilt_x)
        T = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        objs = {k: m.moved(m.tris @ T.T) for k, m in objs.items()}
    if any(turn):
        T = quarter_turns(turn)
        objs = {k: m.moved(m.tris @ T.T) for k, m in objs.items()}
    # The plain part: "Shell" plus any non-decoration pieces (leg dumps split it in two).
    # Not "Studs" (added by builder_app): the fit target leaves out LDraw's studs too.
    plain = ([m.tris for k, m in objs.items() if not k.startswith("VME_") and k != "Studs"]
             or [m.tris for m in objs.values()])
    shell = np.concatenate(plain).reshape(-1, 3)
    # The fit target leaves out LDraw's studs: the original shells have none, and
    # with them the shell's top face can "fit" against the stud sides, lifting a
    # straight-walled part (a Duplo brick) by most of a stud height.
    from .ldraw_lib import STUD_RE
    flat = flatten_part(ldraw_part, skip=STUD_RE.match)
    if not len(flat.tris):
        flat = flatten_part(ldraw_part)
    ld = flat.tris.reshape(-1, 3)
    target = FaceMesh(flat.tris, np.zeros((len(flat.tris), 3, 2)))
    return objs, shell, target, ld


def _search(sample: np.ndarray, target: FaceMesh, ld: np.ndarray):
    """(residual, rotation, offset) of the best of many ICP starts."""
    lo, hi = ld.min(0), ld.max(0)
    tries = []
    for turn in range(4):
        c, s_ = np.cos(turn * np.pi / 2), np.sin(turn * np.pi / 2)
        R = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]).round(12)
        pts = sample @ R.T
        plo, phi = pts.min(0), pts.max(0)
        starts = [(lo + hi) / 2 - (plo + phi) / 2]
        for corner in np.ndindex(2, 2, 2):  # line up each bounding-box corner
            k = np.array(corner, bool)
            starts.append(np.where(k, hi, lo) - np.where(k, phi, plo))
        for t in starts:
            t = _icp(pts, target, t, 3)
            tries.append((_residual(pts, target, t), turn, R, t))
            progress.done(0.5 * len(tries) / 36)  # 36 short starts, then 4 long refinements
    tries.sort(key=lambda x: x[0])
    refined = []
    for _, turn, R, t in tries[:4]:
        t = _icp(sample @ R.T, target, t, 12)
        refined.append((_residual(sample @ R.T, target, t), turn, R, t))
        progress.done(0.5 + 0.5 * len(refined) / 4)
    straight = [r for r in refined if r[1] == 0]
    best = min(refined, key=lambda r: r[0])
    if straight and best[1] != 0 and min(straight, key=lambda r: r[0])[0] < 2 * best[0] + 0.25:
        best = min(straight, key=lambda r: r[0])
    return best[0], best[2], best[3]


SAME_SIZE = 0.1  # LDU: two parts this alike in length along an axis have the same ends on it


def _same_ends(pts: np.ndarray, ld: np.ndarray) -> np.ndarray:
    """Per axis, whether the two parts are equally long on it."""
    return np.abs(np.ptp(pts, axis=0) - np.ptp(ld, axis=0)) <= SAME_SIZE


def _on_box(pts: np.ndarray, ld: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The offset t with the ends lined up on the axes where the two parts are equally long."""
    return np.where(_same_ends(pts, ld), (ld.min(0) + ld.max(0)) / 2 - (pts.min(0) + pts.max(0)) / 2, t)


def _slid(sample: np.ndarray, target: FaceMesh, pts: np.ndarray, ld: np.ndarray) -> np.ndarray:
    """The offset of a part (pts, sample some of them) onto the LDraw part's surface: the boxes' middles
    lined up, then ICP along the axes where the two differ in length. Where they are equally long
    the box is right already, and ICP would only follow what differs inside: LEGO's 1 x 3 brick is
    hollowed out another way than LDraw's, which pulled it 1.25 LDU down (issue #88)."""
    middle = (ld.min(0) + ld.max(0)) / 2 - (pts.min(0) + pts.max(0)) / 2
    return _icp(sample, target, middle, 12, ~_same_ends(pts, ld))


def _icp(pts: np.ndarray, target: FaceMesh, t: np.ndarray, iters: int, free: np.ndarray | None = None) -> np.ndarray:
    """free: the axes it may move along, all when None."""
    for _ in range(iters):
        q = _closest_points(pts + t, target)
        delta = q - (pts + t)
        d = np.linalg.norm(delta, axis=1)
        keep = d < max(np.percentile(d, 70), 1e-6)  # ignore geometry LDraw doesn't model
        step = np.median(delta[keep], axis=0)
        if free is not None:
            step = np.where(free, step, 0.0)
        t = t + step
        if np.linalg.norm(step) < 1e-3:
            break
    return t


def _residual(pts: np.ndarray, target: FaceMesh, t: np.ndarray) -> float:
    return float(np.median(np.linalg.norm(_closest_points(pts + t, target) - (pts + t), axis=1)))


def _lies_off(sample: np.ndarray, target: FaceMesh, pts: np.ndarray, t: np.ndarray) -> float:
    """_residual of a part (pts, sample some of them) placed at t. Of two parts of the same size, seen
    from the LDraw part when that is nearer: LEGO's slope 3298 is hollowed out so differently that
    most of its corners are on the inside, off a part it fits all round."""
    off, ld = _residual(sample, target, t), target.tris.reshape(-1, 3)
    if off > 0.5 and _same_ends(pts, ld).all():
        tris = (pts + t).reshape(-1, 3, 3)
        off = min(off, _residual(ld[:: max(1, len(ld) // 600)], FaceMesh(tris, np.zeros((len(tris), 3, 2))), np.zeros(3)))
    return off


class _TriIndex:
    """Closest points on a triangle mesh, exactly as trying every triangle finds them, but only
    trying the ones that could win: the nearest few by centre give a distance no closer one can
    exceed, and a triangle is only nearer when its centre lies within that plus its own size."""

    def __init__(self, tris: np.ndarray):
        from scipy.spatial import cKDTree
        self.A, self.B, self.C = tris[:, 0], tris[:, 1], tris[:, 2]
        self.c = tris.mean(1)
        self.r = np.linalg.norm(tris - self.c[:, None], axis=2).max(1)
        self.rmax = float(self.r.max())
        self.tree = cKDTree(self.c)

    def closest(self, P: np.ndarray) -> np.ndarray:
        w, _, j = self.nearest(P)
        return w[:, :1] * self.A[j] + w[:, 1:2] * self.B[j] + w[:, 2:3] * self.C[j]

    def nearest(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(barycentric coords on it, squared distance, nearest triangle) for each point."""
        import itertools
        n = len(P)
        k = min(8, len(self.c))
        _, idx = self.tree.query(P, k)
        pi, pj = np.repeat(np.arange(n), k), np.asarray(idx).reshape(n, k).ravel()
        _, d2 = _closest_on_tris(P[pi], self.A[pj], self.B[pj], self.C[pj])
        bound = np.sqrt(d2.reshape(n, k).min(1)) + 1e-9
        balls = self.tree.query_ball_point(P, bound + self.rmax)
        lens = np.fromiter(map(len, balls), int, n)
        bi = np.repeat(np.arange(n), lens)
        bj = np.fromiter(itertools.chain.from_iterable(balls), int, int(lens.sum()))
        near = np.linalg.norm(P[bi] - self.c[bj], axis=1) - self.r[bj] <= bound[bi]
        pi, pj = np.r_[pi, bi[near]], np.r_[pj, bj[near]]
        bary, d2 = _closest_on_tris(P[pi], self.A[pj], self.B[pj], self.C[pj])
        order = np.lexsort((pj, d2, pi))  # per point the nearest, on a tie the first triangle (as argmin)
        first = order[np.r_[True, pi[order][1:] != pi[order][:-1]]]
        return bary[first], d2[first], pj[first]


_INDEXES: dict = {}  # id(tris) -> (tris, _TriIndex): the meshes measured against lately


def tri_index(tris: np.ndarray) -> _TriIndex:
    """The index of a triangle array, kept while the same array is measured against again."""
    hit = _INDEXES.get(id(tris))
    if hit is None or hit[0] is not tris:
        if len(_INDEXES) >= 8:
            _INDEXES.pop(next(iter(_INDEXES)))
        hit = _INDEXES[id(tris)] = (tris, _TriIndex(tris))
    return hit[1]


def _closest_points(points: np.ndarray, mesh: FaceMesh) -> np.ndarray:
    if not len(points):
        return np.empty_like(points)
    return tri_index(mesh.tris).closest(points)


def _closest_on_tris(P, A, B, C):
    """Barycentric coords of the closest point on each triangle (Ericson, vectorised)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    shape = np.broadcast(d1, A[..., 0]).shape
    u = np.zeros(shape); v = np.zeros(shape); w = np.zeros(shape)
    eps = 1e-30
    # Region tests in order of precedence; later masks only apply where unset.
    done = np.zeros(shape, bool)

    def setm(m, uu, vv, ww):
        nonlocal done
        m = m & ~done
        u[m], v[m], w[m] = uu[m] if np.ndim(uu) else uu, vv[m] if np.ndim(vv) else vv, ww[m] if np.ndim(ww) else ww
        done |= m

    one, zero = np.ones(shape), np.zeros(shape)
    setm((d1 <= 0) & (d2 <= 0), one, zero, zero)
    setm((d3 >= 0) & (d4 <= d3), zero, one, zero)
    setm((d6 >= 0) & (d5 <= d6), zero, zero, one)
    t = d1 / np.where(np.abs(d1 - d3) > eps, d1 - d3, eps)
    setm((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - t, t, zero)
    t = d2 / np.where(np.abs(d2 - d6) > eps, d2 - d6, eps)
    setm((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - t, zero, t)
    den = (d4 - d3) + (d5 - d6)
    t = (d4 - d3) / np.where(np.abs(den) > eps, den, eps)
    setm((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), zero, 1 - t, t)
    s = va + vb + vc
    s = np.where(np.abs(s) > eps, s, eps)
    vv, ww = vb / s, vc / s
    setm(np.ones(shape, bool), 1 - vv - ww, vv, ww)
    bary = np.stack([u, v, w], -1)
    Q = bary[..., :1] * A + bary[..., 1:2] * B + bary[..., 2:3] * C
    return bary, ((P - Q) ** 2).sum(-1)

