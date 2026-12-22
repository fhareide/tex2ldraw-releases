"""Summarise an LDD/VME geometry dump OBJ: objects, bounds and UV ranges."""
import sys

import numpy as np

v, vt, objs, cur = [], [], {}, None
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    t = line.split()
    if not t:
        continue
    if t[0] == "v":
        v.append(list(map(float, t[1:4])))
    elif t[0] == "vt":
        vt.append(list(map(float, t[1:3])))
    elif t[0] == "o":
        cur = t[1]; objs[cur] = []
    elif t[0] == "f":
        objs[cur].append([[int(x) - 1 if x else -1 for x in (c.split("/") + ["", ""])[:2]] for c in t[1:]])
v, vt = np.array(v), np.array(vt)
for name, fs in objs.items():
    vi = np.array([c[0] for f in fs for c in f]); ti = np.array([c[1] for f in fs for c in f])
    p = v[vi]; uv = vt[ti]
    print(f"{name:<28} faces {len(fs):4d}  xyz min {p.min(0).round(3)} max {p.max(0).round(3)}  uv min {uv.min(0).round(3)} max {uv.max(0).round(3)}")
