"""tex2ldraw-cli: the part search and the hand-over, as JSON on stdout, for other programs
(LDraw Part Studio runs it). Every command prints one JSON value; on failure {"error": ...}
and exit code 1.

    tex2ldraw-cli search <words> [--printed all|only|hide] [--limit N]
    tex2ldraw-cli moulds <mould>              every element (colour, print) of a design
    tex2ldraw-cli sets [<words>]              sets with 3D instructions
    tex2ldraw-cli set <sku>                   a set's elements
    tex2ldraw-cli export --out DIR (--element ID | --design ID[;REV]) [--materials 1:0,5:0]
    tex2ldraw-cli images element|set <id>...  pictures, downloaded and cached: {id: file or null}
    tex2ldraw-cli index --out FILE            everything the part and set search needs, as one
                                              JSON file, for a program to search by itself
    tex2ldraw-cli status                      the index: sets in it, where the cache is
    tex2ldraw-cli lego-check                  whether this copy can read LEGO's Builder app files

The packaged app runs it as `tex2ldraw cli <command> ...`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def library_mould(mould: str) -> str | None:
    """The LDraw part a mould is, by the quick tests: the LDraw ids Rebrickable lists for it
    (3814 is 973), a file of the same number (with an a-e suffix, or behind a ~Moved to stub).
    Not the keyword scan of every library file rebrickable.library_part ends with: that reads
    the whole library, minutes for a program that starts for every search."""
    from . import rebrickable
    from .autoparts import ldraw_candidates
    from .ldraw_lib import find_file
    for p in (rebrickable.info(mould) or {}).get("ldraw", []):
        if find_file(p + ".dat"):
            return p
    found = ldraw_candidates(mould)
    return found[0] if found else None


INDEX_FORMAT = 1


def write_index(out: str) -> dict:
    """The whole search index as one JSON file (written to out, atomically):

    {"format", "made", "moulds": [{mould, name, element, elements, printed, sets, with, ldraw}],
     "elements": [{element, design, designs, mould, decoration, decorated, name, color, part,
                   words, sets: {sku: count}}],
     "sets": [{sku, name, year, theme}]}

    A search looks in an element's numbers, decoration, name, part and its sets' numbers and
    names (builder_app.element_words): the reader puts those together itself."""
    import time
    from . import builder_app as ba
    cat = ba.catalog()
    els = cat.elements
    moulds, elements = [], []
    stamp = ba._index_stamp()
    for row, _texts, _parts in ba._mould_rows(stamp, int(time.time() // ba.CATALOG_MAX_AGE)):
        moulds.append({**row, "ldraw": library_mould(row["mould"])})
    for key, ie in ba.indexed_elements().items():
        info = els.get(ie.el.element, {})
        elements.append({
            "key": key, "element": ie.el.element, "design": ie.el.design, "designs": ie.designs,
            "mould": ie.moulds[0] if ie.moulds else ie.el.design, "decoration": ie.el.decoration,
            "decorated": ie.el.decorated, "name": info.get("name"), "color": info.get("color"),
            "part": info.get("part"), "sets": ie.sets,
        })
    sets = [{"sku": k, **cat.sets.get(k, {})} for k in ba.skus()]
    data = {"format": INDEX_FORMAT, "made": time.time(), "moulds": moulds, "elements": elements, "sets": sets}
    tmp = out + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, out)
    return {"file": out, "moulds": len(moulds), "elements": len(elements), "sets": len(sets)}


def _element(ie, cat) -> dict:
    from .builder_app import element_dict
    d = element_dict(ie.el, cat)
    d["sets"] = ie.sets
    return d


def run(a) -> object:
    if a.cmd == "lego-check":
        from . import lego
        return lego.check()
    from . import builder_app as ba
    if a.cmd == "search":
        rows = ba.search_moulds(" ".join(a.words), a.printed)
        rows = rows[: a.limit] if a.limit else rows
        for r in rows:  # the mould itself in the library (in_ldraw counts its prints there)
            r["ldraw"] = library_mould(r["mould"])
        # moulds LDraw lacks first, in the search's own order: the reason to search here
        rows.sort(key=lambda r: r["ldraw"] is not None)
        return rows
    if a.cmd == "moulds":
        cat = ba.catalog()
        return [_element(ie, cat) for ie in ba.mould_elements(a.mould)]
    if a.cmd == "sets":
        sets, q = ba.catalog().sets, " ".join(a.words).lower()
        return [{"sku": k, **sets.get(k, {})} for k in ba.skus()
                if q in k or q in (sets.get(k, {}).get("name") or "").lower()]
    if a.cmd == "set":
        cat = ba.catalog()
        return [ba.element_dict(e, cat) for e in ba.set_elements(a.sku)]
    if a.cmd == "export":
        from .handover import export
        design, rev = ba.split_rev(a.design) if a.design else (None, "")
        return export(a.out, design=design, revision=rev, element=a.element, materials=a.materials or "",
                      studs=not a.no_studs, overwrite=a.overwrite)
    if a.cmd == "images":
        out = {}
        for i in a.ids:
            try:
                got = ba.image(a.kind, i)
            except Exception:
                got = None
            if got is None:
                out[i] = None
                continue
            # image() keeps its download in the cache: name the file that holds it
            folder = os.path.join(ba.root(), "cache", "img")
            hit = [f for f in sorted(os.listdir(folder)) if f.startswith(f"{a.kind}_{i}_") and not f.endswith(".none")]
            out[i] = os.path.join(folder, hit[0]) if hit else None
        return out
    if a.cmd == "index":
        return write_index(a.out)
    if a.cmd == "status":
        return {"sets": len(ba.skus()), "indexed": len(ba.indexed_skus()), "cache": ba.root(),
                "index": ba.index_dir()}
    raise ValueError(a.cmd)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tex2ldraw-cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="designs by number, name, element, print or set")
    s.add_argument("words", nargs="*")
    s.add_argument("--printed", choices=("all", "only", "hide"), default="all")
    s.add_argument("--limit", type=int, default=200)
    s = sub.add_parser("moulds", help="every element of a design")
    s.add_argument("mould")
    s = sub.add_parser("sets", help="sets with 3D instructions")
    s.add_argument("words", nargs="*")
    s = sub.add_parser("set", help="a set's elements")
    s.add_argument("sku")
    s = sub.add_parser("export", help="one element or mould as OBJ + JSON for Part Studio")
    s.add_argument("--out", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--element")
    g.add_argument("--design")
    s.add_argument("--materials", help="LEGO colour per region, e.g. 1:0,5:0")
    s.add_argument("--no-studs", action="store_true")
    s.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("images", help="element or set pictures, as cached files")
    s.add_argument("kind", choices=("element", "set"))
    s.add_argument("ids", nargs="+")
    s = sub.add_parser("index", help="the whole search index as one JSON file")
    s.add_argument("--out", required=True)
    sub.add_parser("status", help="the index and cache")
    sub.add_parser("lego-check", help="whether this copy can read LEGO's Builder app files")
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    real, sys.stdout = sys.stdout, sys.stderr  # anything the library prints stays off the JSON
    try:
        out, code = run(a), 0
    except Exception as e:  # one JSON answer either way
        out, code = {"error": f"{type(e).__name__}: {e}"}, 1
    finally:
        sys.stdout = real
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # a pipe on Windows is cp1252 otherwise
    except (AttributeError, ValueError):
        pass
    sys.stdout.write(json.dumps(out, ensure_ascii=False, default=str))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
