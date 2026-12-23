"""Projects: a folder with the printed parts to convert, and how far each one is.

<folder>/tex2ldraw-project.json lists the pieces (one .dat each: one decoration
on one mould, e.g. a torso's front and back), the settings last used on each
and where it was exported; the .dat files go to <folder>/parts. The textures
and OBJs stay where they are (the Builder app folder or the textures folder),
the project only names them. The file is rewritten after every change, through
a temp file so a crash keeps the old one.

A project is a set (data["set"]: its number, data["listing"]: every printed part it has, fetched or
not), the single parts (data["kind"] == "singles") or a list of one's own. The app's home page lists
them all (listed()). Taking a part or a project off its list deletes no file: a removed piece keeps
its settings in data["removed"], and adding it again brings them back.

A piece's state: "skipped", "todo", "done", "outdated" (its settings changed
after the export) or "missing" (exported, but the .dat is gone).
"""
from __future__ import annotations

import filecmp
import hashlib
import json
import os
import re
import shutil
import threading
import time

from . import config

FILE = "tex2ldraw-project.json"
PARTS = "parts"
VERSION = 1
UNFETCHED = "set:"  # before the key of a set's part that has no piece in the project yet
SINGLES = "Single parts"
STATUSES = ("todo", "exported", "skipped")
# the same names as batch.NAME_RE: <decoration>_<index>_VME_<design>_<kind>_<face>_<n>.png
TEX_RE = re.compile(r"^(\d+)_(\d+)_VME_(\d+)_[^_]+_(.+?)_\d+\.png$", re.I)
VOLATILE = ("side",)  # settings that only say what was on screen, not what the .dat looks like


def _side_colors(s: dict) -> dict:
    """Each printed face has its own colour count (sides[f].colors/colorsAuto) and the top-level
    count is just the face on screen. While all faces agree it hashes as before per-face counts
    (top level only), so parts saved then don't turn "changed"; otherwise only the faces count."""
    sides = s.get("sides")
    if not isinstance(sides, dict) or not sides or not all("colorsAuto" in f for f in sides.values()):
        return s
    counts = {(bool(f["colorsAuto"]), None if f["colorsAuto"] else f.get("colors")) for f in sides.values()}
    strip = ("colors", "colorsAuto")
    s = dict(s, sides={k: {n: v for n, v in f.items() if n not in strip} if len(counts) == 1
                       else {n: v for n, v in f.items() if not (n == "colors" and f["colorsAuto"])}
                       for k, f in sides.items()})
    return s if len(counts) == 1 else {k: v for k, v in s.items() if k not in strip}


def settings_hash(settings: dict | None) -> str:
    s = _side_colors({k: v for k, v in (settings or {}).items() if k not in VOLATILE})
    return hashlib.sha1(json.dumps(s, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def piece_key(texture: str) -> str:
    """Textures of one printed mould share a key ("1000352_1_11003816"); other images are their own piece."""
    m = TEX_RE.match(os.path.basename(texture))
    return f"{m.group(1)}_{m.group(2)}_{m.group(3)}" if m else os.path.splitext(os.path.basename(texture))[0]


def folder_name(name: str) -> str:
    """A project name as a folder name that works everywhere ("10305 Lion Knights' Castle")."""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", name)
    s = re.sub(r"\s+", " ", s).strip().rstrip(". ")
    return s[:80].rstrip(". ") or "tex2ldraw project"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class Project:
    def __init__(self, folder: str, data: dict):
        self.folder = os.path.abspath(folder)
        self.data = data
        self.lock = threading.RLock()

    # -- files -------------------------------------------------------------
    @property
    def path(self) -> str:
        return os.path.join(self.folder, FILE)

    @property
    def kind(self) -> str:
        """"singles", "set" or "project" (a list of one's own)."""
        return "singles" if self.data.get("kind") == "singles" else "set" if self.data.get("set") else "project"

    @property
    def sku(self) -> str:
        """The set this is, or the one set every part of it is from ("" for none)."""
        if self.data.get("set") or self.kind == "singles":
            return self.data.get("set") or ""
        skus = {it.get("source") or "" for it in self.items}
        sku = skus.pop() if len(skus) == 1 else ""
        return "" if sku.startswith("ldd-") else sku

    @property
    def parts_dir(self) -> str:
        if self.kind == "singles":  # beside their list, in the folder Settings names
            return self.folder
        return os.path.join(self.folder, PARTS)

    @property
    def name(self) -> str:
        return self.data.get("name") or os.path.basename(self.folder)

    @property
    def items(self) -> list[dict]:
        return self.data["items"]

    @classmethod
    def open(cls, folder: str, create: bool = False, name: str = "") -> "Project":
        """The project in a folder; a new empty one there (called name) when create is set."""
        folder = os.path.abspath(folder)
        path = os.path.join(folder, FILE)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or data.get("version", 0) > VERSION:
                raise ValueError(f"{path} is not a project this version can read")
            data.setdefault("items", [])
            data.setdefault("sources", [])
            return cls(folder, data)
        if not create:
            raise FileNotFoundError(f"no {FILE} in {folder}")
        p = cls(folder, {"version": VERSION, "name": name or os.path.basename(folder), "created": _now(),
                         "sources": [], "items": []})
        p.save()
        return p

    def save(self):
        with self.lock:
            os.makedirs(self.folder if self.kind == "singles" else self.parts_dir, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=1)
            # Dropbox, OneDrive and virus scanners hold a file they just saw change for a moment
            for wait in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 0):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:
                    if not wait:
                        raise
                    time.sleep(wait)

    # -- items -------------------------------------------------------------
    def item(self, key: str) -> dict:
        for it in self.items:
            if it["key"] == key:
                return it
        raise KeyError(f"no part {key!r} in the project")

    def add_textures(self, textures: list[str], info: dict | None = None, source: dict | None = None,
                     save: bool = True) -> list[str]:
        """Add the pieces these textures make up (info: element, name, color, part); keys of the new ones.
        A piece already in the project keeps its settings and status and gains any new textures,
        and takes whichever of the four the caller knows. None of them is ever typed by hand:
        they are looked up at import, so importing a piece again is how one imported before the
        lookup improved picks the better answer up. A caller with nothing to say leaves them be.
        A piece taken off the list before comes back with its settings, and counts as new.
        save=False leaves writing the file to the caller (one write for a whole set)."""
        info = info or {}
        groups: dict = {}
        for t in textures:
            groups.setdefault(piece_key(t), []).append(os.path.basename(t))
        added = []
        with self.lock:
            have = {it["key"]: it for it in self.items}
            for key, tex in groups.items():
                if key not in have and key in self.data.get("removed", {}):
                    have[key] = self.data["removed"].pop(key)
                    self.items.append(have[key])
                    added.append(key)
                if key in have:
                    have[key]["textures"] = sorted(set(have[key]["textures"]) | set(tex))
                    for f in ("element", "name", "color", "part"):
                        have[key][f] = info.get(f) or have[key].get(f, "")
                    continue
                m = TEX_RE.match(tex[0])
                # stickers have no design in their names: info says it ("sticker-6480908")
                self.items.append({"key": key, "decoration": m.group(1) if m else "",
                                   "design": m.group(3) if m else info.get("design", ""),
                                   "textures": sorted(tex), "element": info.get("element", ""),
                                   "name": info.get("name", ""), "color": info.get("color", ""),
                                   "part": info.get("part", ""), "source": (source or {}).get("sku", ""),
                                   "status": "todo", "settings": None, "export": None, "added": _now()})
                added.append(key)
            if source and source not in self.data["sources"]:
                self.data["sources"].append(source)
            if save:
                self.save()
        return added

    def update(self, key: str, settings: dict | None = None, status: str | None = None) -> dict:
        with self.lock:
            it = self.item(key)
            if settings is not None:
                it["settings"] = settings
            if status is not None:
                if status not in STATUSES:
                    raise ValueError(f"unknown status {status!r}")
                # back from skipped: done again if the export is still there
                it["status"] = "exported" if status == "todo" and it.get("export") else status
            self.save()
            return it

    def mark_exported(self, key: str, file: str, settings: dict | None) -> dict:
        with self.lock:
            it = self.item(key)
            if settings is not None:
                it["settings"] = settings
            rel = os.path.relpath(os.path.abspath(file), self.folder)
            it["export"] = {"file": rel.replace(os.sep, "/") if not rel.startswith("..") else os.path.abspath(file),
                            "at": _now(), "hash": settings_hash(it["settings"])}
            it["status"] = "exported"
            self.save()
            return it

    def link(self, found: dict[str, dict]) -> list[str]:
        """Put prints saved before on the list with their .dat files where they are (earlier.parts());
        the keys of those that were not here, or here but not saved."""
        out = []
        with self.lock:
            for key, f in found.items():
                if key in self.data.get("removed", {}):
                    continue
                it = next((it for it in self.items if it["key"] == key), None)
                if it and it.get("export"):
                    continue
                if not it:
                    self.add_textures(f["textures"], {"name": f["title"]}, save=False)
                    it = self.item(key)
                it["export"] = {"file": f["file"], "at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(f["at"])),
                                "linked": True, "title": f["title"]}
                it["status"] = "exported"
                out.append(key)
            if out:
                self.save()
        return out

    def remove(self, keys) -> None:
        """Take parts off the list; no file goes. A piece is kept aside with its settings, for restore()
        and for when it is added again; a set's part not fetched yet ("set:...") is only hidden."""
        keys = set(keys)
        with self.lock:
            aside = self.data.setdefault("removed", {})
            aside.update({it["key"]: it for it in self.items if it["key"] in keys})
            self.data["unlisted"] = sorted(set(self.data.get("unlisted", [])) | {k for k in keys if k.startswith(UNFETCHED)})
            self.data["items"] = [it for it in self.items if it["key"] not in keys]
            asm = self.assembly
            for slot in [s for s, v in asm.items() if v.get("key") in keys]:
                del asm[slot]
            self.save()

    def restore(self, keys) -> list[str]:
        """Put removed parts back on the list as they were; the keys that were there to put back."""
        with self.lock:
            aside = self.data.get("removed", {})
            back = [k for k in keys if k in aside or k in self.data.get("unlisted", [])]
            self.data["items"] += [aside.pop(k) for k in back if k in aside]
            self.data["items"].sort(key=lambda it: it.get("added") or "")
            self.data["unlisted"] = [k for k in self.data.get("unlisted", []) if k not in back]
            self.save()
            return back

    # -- a set's printed parts -----------------------------------------------
    def set_listing(self, sku: str, listing: list[dict]) -> None:
        """This is the set sku, with these printed parts: {key (the Builder app element's), pieces
        (the keys its textures make), element, name, color, part}."""
        with self.lock:
            self.data["set"], self.data["listing"] = sku, listing
            self.save()

    def unfetched(self) -> list[dict]:
        """The set's printed parts with no piece here yet, those taken off the list left out."""
        with self.lock:
            have = {it["key"] for it in self.items} | set(self.data.get("removed", {}))
            hidden, out = set(self.data.get("unlisted", [])), []
            for e in self.data.get("listing", []):
                if have & set(e["pieces"]) or UNFETCHED + e["key"] in hidden:
                    continue
                have |= set(e["pieces"])  # the same print on another colour of the part is one piece
                out.append(e)
            return out

    # -- the minifig shown in the 3D view ------------------------------------
    @property
    def assembly(self) -> dict:
        """slot -> {"key": a piece}, {"plain": True, "color": code} or {"none": True} (left empty on purpose,
        not filled in automatically); slots left out are not drawn."""
        return self.data.setdefault("assembly", {})

    def set_assembly(self, assembly: dict) -> dict:
        with self.lock:
            have = {it["key"] for it in self.items}
            self.data["assembly"] = {s: v for s, v in assembly.items()
                                     if isinstance(v, dict) and (v.get("plain") or v.get("none") or v.get("key") in have)}
            self.save()
            return self.data["assembly"]

    def export_path(self, it: dict) -> str | None:
        e = it.get("export")
        return os.path.join(self.folder, e["file"]) if e else None

    def state(self, it: dict) -> str:
        if it.get("status") == "skipped":
            return "skipped"
        e = it.get("export")
        if not e or it.get("status") != "exported":
            return "todo"
        if not os.path.isfile(self.export_path(it)):
            return "missing"
        if e.get("linked"):  # saved before the app kept its settings: nothing to compare with
            return "done"
        return "done" if e.get("hash") == settings_hash(it.get("settings")) else "outdated"

    def counts(self) -> dict:
        c = {"todo": 0, "done": 0, "outdated": 0, "missing": 0, "skipped": 0}
        for it in self.items:
            c[self.state(it)] += 1
        c["total"] = len(self.items)
        return c


# -- recent projects (next to the settings file) ------------------------------
def _recent_file() -> str:
    return os.path.join(os.path.dirname(config.config_path()), "projects.json")


def _recent_data() -> dict:
    try:
        with open(_recent_file(), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_recent(d: dict):
    os.makedirs(os.path.dirname(_recent_file()), exist_ok=True)
    with open(_recent_file(), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


def recent() -> list[str]:
    """Project folders opened lately, newest first (only those still there)."""
    return [p for p in _recent_data().get("recent", []) if os.path.isfile(os.path.join(p, FILE))]


def last() -> str | None:
    p = _recent_data().get("last")
    return p if p and os.path.isfile(os.path.join(p, FILE)) else None


def remember(folder: str | None):
    """Note the open project (None: closed), to reopen it on the next start."""
    d = _recent_data()
    d["last"] = folder
    if folder:
        _list(d, folder)
        d["recent"] = [folder] + [p for p in d.get("recent", []) if os.path.normcase(p) != os.path.normcase(folder)][:9]
    _write_recent(d)


# -- the projects on the home page ----------------------------------------------
# projects.json: "list" the folders shown, "off" those taken off it, "singles" the single parts' one.
def _same(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)  # Projects and projects are one folder on most Macs and PCs
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _list(d: dict, folder: str, at: int = 0) -> None:
    d.setdefault("list", list(d.get("recent", [])))
    if d.get("singles") and _same(folder, d["singles"]):
        return
    d["off"] = [p for p in d.get("off", []) if not _same(p, folder)]
    if not any(_same(p, folder) for p in d["list"]):
        d["list"].insert(max(0, at), folder)


def listed() -> list[str]:
    """The project folders on the home page, newest first (only those still there). The first time
    they are the ones opened lately."""
    d = _recent_data()
    return [p for p in d.get("list", d.get("recent", [])) if os.path.isfile(os.path.join(p, FILE))]


def unlist(folder: str) -> int:
    """Take a project off the home page, its folder left as it is; the place it had."""
    d = _recent_data()
    d.setdefault("list", list(d.get("recent", [])))
    at = next((i for i, p in enumerate(d["list"]) if _same(p, folder)), 0)
    d["list"] = [p for p in d["list"] if not _same(p, folder)]
    d["recent"] = [p for p in d.get("recent", []) if not _same(p, folder)]
    d["off"] = [folder] + [p for p in d.get("off", []) if not _same(p, folder)]
    if d.get("last") and _same(d["last"], folder):
        d["last"] = None
    _write_recent(d)
    return at


def relist(folder: str, at: int = 0) -> None:
    d = _recent_data()
    _list(d, folder, at)
    _write_recent(d)


def known() -> list[str]:
    """Every project folder ever noted, those taken off the home page or gone since too."""
    d = _recent_data()
    return list(dict.fromkeys(d.get("list", []) + d.get("recent", []) + d.get("off", [])
                              + ([d["singles"]] if d.get("singles") else [])))


def is_singles(folder: str) -> bool:
    try:
        return Project.open(folder).kind == "singles"
    except (OSError, ValueError):
        return False


def looked_for_earlier(done: bool = False) -> bool:
    """Whether work from before the home page has been looked for (done: it has now)."""
    d = _recent_data()
    if done and not d.get("earlier"):
        d["earlier"] = True
        _write_recent(d)
    return bool(d.get("earlier"))


def find_set(sku: str) -> str | None:
    """The folder of the set's project, also when it was taken off the home page: the one made for
    the set, else one from before that is named after it and has only its parts."""
    d, named = _recent_data(), None
    for folder in listed() + [p for p in d.get("off", []) if os.path.isfile(os.path.join(p, FILE))]:
        try:
            p = Project.open(folder)
        except (OSError, ValueError):
            continue
        if p.data.get("set") == sku:
            return p.folder
        if not named and p.kind == "project" and p.sku == sku and re.match(rf"{re.escape(sku)}\b", p.name):
            named = p.folder
    return named


def free_folder(parent: str, name: str) -> str:
    """parent/name, numbered when something else is there."""
    base = path = os.path.join(parent, folder_name(name))
    n = 2
    while os.path.exists(path):
        path, n = f"{base} {n}", n + 1
    return path


class Unreachable(ValueError):
    """The folder the single parts are in can't be read or made now."""


def singles(create: bool = False) -> Project | None:
    """The single parts: their list is in the folder they are saved to (Settings), made at the first
    one. It goes along when Settings names another folder; the parts saved before stay where they are."""
    d = _recent_data()
    has = lambda f: bool(f) and os.path.isfile(os.path.join(f, FILE))  # noqa: E731
    old, folder = d.get("singles"), os.path.abspath(config.get("out_dir") or SINGLES)
    if has(folder) and not is_singles(folder):  # a project's own folder
        folder = os.path.join(folder, SINGLES)
    if not has(folder):
        if has(old):
            try:
                _move_list(old, folder)
            except OSError:  # that folder can't be written to: the list stays
                folder = old
        elif create:
            try:
                Project(folder, {"version": VERSION, "name": SINGLES, "kind": "singles", "created": _now(),
                                 "sources": [], "items": []}).save()
            except OSError as e:  # on a drive that isn't connected, say
                raise Unreachable(f"The single parts folder can't be used: {folder}. Connect its drive, or pick another folder in Settings.") from e
        else:
            return None
    if old != folder:
        d["singles"] = folder
        if old:
            d["recent"] = [folder if _same(p, old) else p for p in d.get("recent", [])]
            if d.get("last") and _same(d["last"], old):
                d["last"] = folder
        _write_recent(d)
    return Project.open(folder)


def move_saved() -> int:
    """Move the parts saved right in the work folder, where they went by default up to 0.34.0, to the single
    parts folder, once: every .dat with the halves in s and the pictures in textures they use. All or nothing:
    they are copied and compared first, and stay when one is in the way. How many parts were moved."""
    d, work, new = _recent_data(), config.work_dir(), config.get("out_dir")
    if d.get("moved") or not _same(new, config.defaults()["out_dir"]) or _same(work, new):
        return 0  # a folder of the user's own choice is left alone
    if os.environ.get("TEX2LDRAW_CONFIG") and not os.environ.get("TEX2LDRAW_WORK"):
        return 0  # settings for a trial: not the ones the user's own folder goes with
    try:
        names = os.listdir(work)
    except OSError:
        return 0
    dats = [n for n in names if n.lower().endswith(".dat") and os.path.isfile(os.path.join(work, n))]
    moved = 0
    # one that is a project's or an LDraw library is not a pile of saved parts
    if dats and not any(n in names for n in (FILE, "LDConfig.ldr", "parts", "p")):
        files = list(dats)
        try:
            if "s" in names:
                files += [os.path.join("s", n) for n in os.listdir(os.path.join(work, "s")) if n.lower().endswith(".dat")]
            if "textures" in names:
                text = ""
                for f in files:
                    with open(os.path.join(work, f), encoding="utf-8", errors="replace") as fh:
                        text += "".join(line for line in fh if "TEXMAP" in line).lower()
                files += [os.path.join("textures", n) for n in os.listdir(os.path.join(work, "textures")) if n.lower() in text]
        except OSError:
            return 0
        pairs = [(os.path.join(work, f), os.path.join(new, f)) for f in files]
        if any(os.path.exists(b) and not filecmp.cmp(a, b, shallow=False) for a, b in pairs):
            return 0
        made = []
        try:
            for a, b in pairs:
                if not os.path.exists(b):
                    os.makedirs(os.path.dirname(b), exist_ok=True)
                    made.append(b)
                    shutil.copy2(a, b)
                if not filecmp.cmp(a, b, shallow=False):
                    raise OSError(f"{b} is not the same as {a}")
            p = singles()  # the list names the files where they are now, before the old ones go
            if p:
                where = {os.path.normcase(os.path.abspath(a)): f for f, (a, _) in zip(files, pairs)}
                for it in [*p.items, *p.data.get("removed", {}).values()]:
                    f = it.get("export") and where.get(os.path.normcase(os.path.abspath(p.export_path(it))))
                    if f:
                        it["export"]["file"] = f.replace(os.sep, "/")
                p.save()
        except OSError:  # no room, say: as it was
            for b in made:
                if os.path.exists(b):
                    os.remove(b)
            return 0
        for a, _ in pairs:
            try:
                os.remove(a)
            except OSError:  # open in another program: a copy stays
                pass
        for sub in ("s", "textures"):
            try:
                os.rmdir(os.path.join(work, sub))  # only when nothing else is in it
            except OSError:
                pass
        moved = len(dats)
    d = _recent_data()
    d["moved"] = True
    _write_recent(d)
    return moved


def _move_list(old: str, new: str) -> None:
    p = Project.open(old)
    for it in [*p.items, *p.data.get("removed", {}).values()]:
        if it.get("export"):
            it["export"]["file"] = os.path.abspath(p.export_path(it))
    Project(new, p.data).save()
    os.remove(p.path)
    try:
        os.rmdir(p.folder)  # only when nothing else is in it
    except OSError:
        pass
