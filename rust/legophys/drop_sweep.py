"""Corner-drop sensitivity: release speed / energy ratio over small perturbations of the drop x offset and
corner yaw, legophys vs Rapier. Chaotic impacts are compared as distributions, not single drops.
usage: drop_sweep.py WHEELDIR PART HEIGHT [engine=both|lp|rapier]"""
import json, math, os, sys
sys.path.insert(0, sys.argv[1])
FT = os.environ.get("FT", "/workspace/wt-ft-suite2/rust/legophys/fasttests")
sys.path.insert(0, FT)
import numpy as np
import drop_rebound as dr
from lp_scene import quat_axis, quat_mul
part, h = sys.argv[2], float(sys.argv[3])
eng = sys.argv[4] if len(sys.argv) > 4 else "both"
base_scene = dr.scene
rows = []
for dx in (0.0035, 0.0040, 0.0045):
    for yaw in (-2.0, 0.0, 2.0):
        ori = quat_mul(quat_axis([0, 0, 1], math.radians(yaw)), dr.ORIENT["corner"])
        def scene(p, hh, o, base=None, dx=dx, ori=ori):
            sc, i = base_scene(p, hh, "corner", base)
            m, x, q = sc.items[i]
            sc.items[i] = (m, [dx, x[1], x[2]], ori)
            return sc, i
        dr.scene = scene
        r = {"dx_mm": dx * 1e3, "yaw": yaw}
        if eng in ("both", "lp"):
            m = dr.run_legophys(part, h, "corner", "3001")
            r["lp"] = (m or {}).get("release_hspeed"), (m or {}).get("energy_ratio")
        if eng in ("both", "rapier"):
            m = dr.run_rapier(part, h, "corner", "3001")
            r["rapier"] = (m or {}).get("release_hspeed"), (m or {}).get("energy_ratio")
        print(json.dumps(r), flush=True)
        rows.append(r)
for k in ("lp", "rapier"):
    v = [r[k][0] for r in rows if k in r and r[k][0] is not None]
    e = [r[k][1] for r in rows if k in r and r[k][1] is not None]
    if v:
        print(k, "release m/s median %.3f [%.3f, %.3f]  energy ratio median %.3f max %.3f" % (np.median(v), min(v), max(v), np.median(e), max(e)))
