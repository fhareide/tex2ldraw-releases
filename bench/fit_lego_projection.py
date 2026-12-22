"""Refit the stored LEGO projection (surfaces.LEGO_HEAD / LEGO_TORSO) from the GeomDump OBJs.

    python -m bench.fit_lego_projection
"""
import numpy as np

from tex2ldraw.geomdump import DEFAULT_GEOMDUMP
from tex2ldraw.surfaces import _fitted

FACES = [("head-front", "3626", "VME_11003626_2DP_Front_1"), ("head-back", "3626", "VME_11003626_2DP_Back_1"),
         ("torso-front", "3814", "VME_11003814_2DP_Front_1"), ("torso-back", "3814", "VME_11003814_2DP_Back_2")]

np.set_printoptions(precision=4, suppress=True)
for name, design, obj in FACES:
    fit = _fitted(name, design, obj, DEFAULT_GEOMDUMP)
    if fit is None:
        print(f"{name}: no GeomDump mesh for {obj}")
        continue
    m, res = fit
    shown = (f"cu={m.cu:.2f} su={m.su:.3f} cv={m.cv:.2f} sv={m.sv:.3f}" if name.startswith("head")
             else np.array2string(m, separator=", "))
    print(f"{name} ({obj}, residual {res:.2f} px): {shown}")
