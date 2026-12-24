"""LDraw colour table loading and colour-space helpers."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config

# Finishes that make poor print colours; skipped unless explicitly allowed.
SKIP_FINISHES = ("ALPHA", "CHROME", "METAL", "RUBBER", "MATERIAL", "PEARLESCENT", "LUMINANCE")
# Metallic and pearl inks are real print colours, so these finishes stay eligible.
PRINT_FINISHES = ("METAL", "PEARLESCENT")
# Colour families that never appear in modern prints.
SKIP_PREFIXES = ("Modulex_", "Fabuland_", "Obsolete_", "Electric_", "Conductive_", "Magnet")
SKIP_SUFFIXES = ("_Ink",)
# Never picked for a print by themselves, though LEGO's textures have shades nearest them; all can
# still be chosen by hand. No official LDraw print has Flat_Silver (315) or Titanium_Metallic (316):
# authors write LEGO's silver as Metallic_Silver (80; its ink in data/lego_inks.json is that shade)
# and its titanium as Metallic_Dark_Grey (87, the same value in LDConfig). Light_Lime (120) is what
# LEGO's textures make of Yellowish_Green (326, #D7E696 in them): every print Rebrickable names that
# colour in came out as it, and LEGO's 3D instructions have no printed part in Light_Lime plastic.
NOT_IN_PRINTS = (120, 315, 316)

# The library folder when this module was imported (scripts in bench/ use it);
# the package itself reads config.ldraw_dir() at call time.
DEFAULT_LDRAW_DIR = config.ldraw_dir()

_COLOUR_RE = re.compile(r"^0\s+!COLOUR\s+(\S+)\s+CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})(.*)$")


@dataclass(frozen=True)
class LDColor:
    code: int
    name: str
    rgb: tuple[int, int, int]
    finish: str  # "" for solid


def find_ldconfig(path: str | None = None) -> str:
    """LDConfig.ldr: given, from LDRAW_LDCONFIG, or the library's (which may be in complete.zip)."""
    from .library import find
    for p in [path, os.environ.get("LDRAW_LDCONFIG")]:
        if p and os.path.isfile(p):
            return p
    try:
        found = find("LDConfig.ldr")
    except OSError:
        found = None
    if found:
        return found
    raise FileNotFoundError("LDConfig.ldr not found; set the LDraw folder in the UI settings, pass --ldconfig or set LDRAWDIR")


_LEGOID_RE = re.compile(r"^0\s+//\s*LEGOID\s+([\d\s/]+?)\s+-")


def lego_colors(path: str | None = None) -> dict[str, int]:
    """LEGO colour (material) id -> LDraw colour code, from the "// LEGOID 192 - Reddish Brown"
    comment LDConfig.ldr puts above each colour ("1 / 426" when LEGO has two ids for it)."""
    from .library import read_text
    out: dict[str, int] = {}
    ids: list[str] = []
    for line in read_text(find_ldconfig(path)).splitlines():
        line = line.strip()
        m = _LEGOID_RE.match(line)
        if m:
            ids = [i.strip() for i in m.group(1).split("/") if i.strip()]
            continue
        c = _COLOUR_RE.match(line)
        if c:
            for i in ids:
                out.setdefault(i, int(c.group(2)))
        ids = []
    return out


def load_ldconfig(path: str | None = None) -> dict[int, LDColor]:
    colors: dict[int, LDColor] = {}
    from .library import read_text
    for line in read_text(find_ldconfig(path)).splitlines():
        m = _COLOUR_RE.match(line.strip())
        if not m:
            continue
        name, code, hexv, rest = m.groups()
        rgb = tuple(int(hexv[i:i + 2], 16) for i in (0, 2, 4))
        finish = next((k for k in SKIP_FINISHES if k in rest.upper()), "")
        colors[int(code)] = LDColor(int(code), name, rgb, finish)
    return colors


def candidate_colors(colors: dict[int, LDColor], allowed: list[int] | None = None) -> list[LDColor]:
    """Colours a print may snap to: an explicit list, or every solid colour a print is likely to use."""
    if allowed:
        return [colors[c] for c in allowed if c in colors]
    return [c for c in colors.values()
            if (not c.finish or c.finish in PRINT_FINISHES) and c.code not in (16, 24, *NOT_IN_PRINTS)
            and not c.name.startswith(SKIP_PREFIXES) and not c.name.endswith(SKIP_SUFFIXES)]


@lru_cache(maxsize=1)
def lego_inks() -> dict[int, tuple[int, int, int]]:
    """LDraw code -> the colour LEGO's textures give that ink, where it is far from LDConfig's
    (black is #323232 in them, nearer Metallic_Dark_Grey than Black). Fitted from the official
    patterns of the same prints by bench/fit_inks.py; palette.quantize matches either colour."""
    try:
        with open(os.path.join(os.path.dirname(__file__), "data", "lego_inks.json"), encoding="utf-8") as f:
            return {int(c): tuple(v["rgb"]) for c, v in json.load(f)["inks"].items()}
    except (OSError, ValueError, KeyError):
        return {}


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB uint8/float array (..., 3) in 0-255 -> CIE Lab (D65)."""
    # Each branch only where it applies, written in place: the same numbers as np.where, 15 % faster
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = ((c + 0.055) / 1.055) ** 2.4
    low = c <= 0.04045
    lin[low] = c[low] / 12.92
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.cbrt(xyz)
    low = xyz <= 216 / 24389
    f[low] = (24389 / 27 * xyz[low] + 16) / 116
    out = np.empty(f.shape)
    out[..., 0] = 116 * f[..., 1] - 16  # L
    out[..., 1] = 500 * (f[..., 0] - f[..., 1])  # a
    out[..., 2] = 200 * (f[..., 1] - f[..., 2])  # b
    return out
