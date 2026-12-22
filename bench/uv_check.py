"""Compare UV-driven and projected surfaces on a few textures: cells, faces, mesh integrity."""
import os
import sys
import time

from shapely.geometry import Polygon
from shapely.ops import unary_union

from tex2ldraw.pipeline import Options, convert
from tex2ldraw.score import mesh_check
from tex2ldraw.surfaces import SURFACES, surface_for

T = os.environ.get("TEX2LDRAW_TEXTURES", "")
CASES = [("head-front", "1000023_0_VME_11003626_2DP_Front_1.png"),
         ("torso-front", "1000076_0_VME_11003814_2DP_Front_1.png")] if len(sys.argv) < 3 else [(sys.argv[1], sys.argv[2])]
for name, f in CASES:
    t = time.time()
    s = surface_for(name, os.path.join(T, f))
    t1 = time.time() - t
    r = convert(os.path.join(T, f), Options(), s)
    dom = unary_union([Polygon(c.poly).buffer(0) for c in r.surface.cells])
    r0 = convert(os.path.join(T, f), Options(), SURFACES[name]())
    print(f"{name}: cells {len(s.cells)} [{s.mapping}] | "
          f"faces {len(r.faces)} (projection {len(r0.faces)}) | {mesh_check(r.faces, r.work_w, r.work_h, domain=dom)} | "
          f"surface {t1:.1f}s total {time.time() - t:.1f}s")
