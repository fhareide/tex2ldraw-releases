"""The one way to LEGO's Builder app: what the program can ask for, and nothing of how.

The answers come from lego-bridge, a separate program that is not part of this repo
(lego_program.py): the one TEX2LDRAW_LEGO_BRIDGE names, else the installed one. A copy of
tex2ldraw without it still runs: available() is False and every question raises Unavailable. Arguments and answers are plain values, lego_model's data and file paths. A path is
where the file asked for is kept: it is read from there when it is there already (since: unless
it is older than this time stamp).
"""
from __future__ import annotations

from . import lego_program
from .lego_model import Brick, Element, SheetBundle, StickerSheet


class Unavailable(RuntimeError):
    def __init__(self, why: str = ""):
        super().__init__("This copy of tex2ldraw can't fetch from LEGO's Builder app" + (f": {why}" if why else ""))


def _backend() -> lego_program.Program:
    argv = lego_program.named() or lego_program.installed()
    if argv is None:
        raise Unavailable()
    return lego_program.program(argv)


def _ask(method: str, args: dict, events: dict | None = None, cancelled=None):
    to = _backend()
    try:
        return to.ask(method, args, events, cancelled)
    except lego_program.NotStarted as e:
        raise Unavailable(str(e)) from None


def available() -> bool:
    try:
        _backend().start()
        return True
    except (Unavailable, lego_program.NotStarted):
        return False


def check() -> dict:
    """Try the lego-bridge program out, for a packaged app; raises Unavailable when it is not whole."""
    to = _backend()
    try:
        return {"program": to.argv[0], **lego_program.check(to.argv)}
    except lego_program.NotStarted as e:
        raise Unavailable(str(e)) from None


# -- sets ------------------------------------------------------------------
def skulist() -> list[str]:
    """Product numbers that have 3D instructions."""
    return _ask("skulist", {})


def instructions(sku: str, path: str, since: float = 0) -> dict | None:
    """A set's building instructions, None when it has none."""
    return _ask("instructions", {"sku": sku, "path": path, "since": since})


def model(bi: dict, path: str, keep: bool = True) -> tuple[str, bool]:
    """(the model of one of a set's instructions, whether it was downloaded). keep=False: a
    download is not written to path."""
    return _ask("model", {"bi": bi, "path": path, "keep": keep})


def booklets(page: str) -> list[dict]:
    """[{name, size, url}] of the PDF booklets on a set's instructions page."""
    return _ask("booklets", {"page": page})


def picture_url(kind: str, ident: str, info: dict | None = None) -> str | None:
    """Where LEGO's picture of an "element" or a "set" (info: its instructions) is, if any."""
    return _ask("picture_url", {"kind": kind, "ident": ident, "info": info})


def crawl(todo: list[str], index_dir: str, sets_dir: str, models_dir: str, since: float,
          delay: tuple[float, float], step=None, cancelled=lambda: False, indexed=None) -> int:
    """Write each set's elements to index_dir/<sku>.json, with a random pause of delay seconds
    after each download; how many were done. step(i, n, sku) before and indexed() after each set."""
    return _ask("crawl", {"todo": todo, "index_dir": index_dir, "sets_dir": sets_dir, "models_dir": models_dir,
                          "since": since, "delay": list(delay)}, {"step": step, "indexed": indexed}, cancelled)


# -- what a model says -----------------------------------------------------
def elements(text: str) -> list[Element]:
    """The elements in a model, merged by element id, with their counts."""
    return _ask("elements", {"text": text})


def stickers(text: str, bi: tuple[str, str] = ("", "")) -> list[StickerSheet]:
    """The sticker sheets a model uses, with every sticker and where each one is stuck."""
    return _ask("stickers", {"text": text, "bi": list(bi)})


def texture_materials(path: str) -> dict[str, list[str]]:
    """Texture name -> the LEGO colour id of each region of the many-coloured part it is on, in
    the model at path."""
    return _ask("texture_materials", {"path": path})


def texture_designs(path: str) -> list[tuple[str, str]]:
    """(texture design ID, the mould it is printed on) for every print in the model at path."""
    return _ask("texture_designs", {"path": path})


def part_materials(text: str, textures: set[str]) -> list[str]:
    """The LEGO colour id of each region of the part that carries one of these textures."""
    return _ask("part_materials", {"text": text, "textures": sorted(textures)})


# -- moulds, prints and stickers -------------------------------------------
def revisions(kind: str, ident: str) -> list[str]:
    """Revisions there are of a brick or decoration (kind "Bricks" / "Decorations"), oldest first."""
    return _ask("revisions", {"kind": kind, "ident": ident})


def brick(design: str, revision: str, path: str, download: bool = True) -> Brick | None:
    """A mould. LookupError when there is none; download=False: None unless its file is at path."""
    return _ask("brick", {"design": design, "revision": revision, "path": path, "download": download})


def decoration(deco: str, revision: str, path: str) -> dict[str, bytes]:
    """A decoration's textures: name -> PNG. LookupError when there is none."""
    return _ask("decoration", {"deco": deco, "revision": revision, "path": path})


def sheet_ref(sku: str, bi_id: str, bi_rev: str, sheet: str, sheet_rev: str, path: str,
              since: float = 0) -> tuple[str, str]:
    """(id, revision) of a sticker sheet's file for one set of instructions."""
    return _ask("sheet_ref", {"sku": sku, "bi_id": bi_id, "bi_rev": bi_rev, "sheet": sheet,
                              "sheet_rev": sheet_rev, "path": path, "since": since})


def sticker_sheet(ident: str, revision: str, path: str) -> SheetBundle:
    """A sticker sheet's textures and meshes. LookupError when there is none."""
    return _ask("sticker_sheet", {"ident": ident, "revision": revision, "path": path})
