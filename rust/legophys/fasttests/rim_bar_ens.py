"""rim_bar_30374_rolls_into_rim n=20 nudge ensemble (probe, legophys only): start x += k*4e-8 m, k=0..N-1.
Per run: mm past the rim face, final z error (mm), final speed (mm/s), rebound = max x - final x (mm).
usage: python rim_bar_ens.py [n=20]  (run with the build's python) -> one JSON line"""
import json, math, os, statistics, sys, glob, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legophys
from lp_scene import Scene, DT
from scenes import _rim_world, RIM_INNER, TABLE_Z, quat_axis, Trace
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
man = json.load(open(glob.glob("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/seed_00745/pieces/30374.json")[0]))
r, v0 = 0.0016, 0.3
z_rest = TABLE_Z + r - 5e-6
rows = []
for k in range(n):
    sc = Scene()
    sc.add(man, [0.34 + k * 4e-8, 0.0, z_rest], quat_axis([1, 0, 0], -math.pi / 2))
    w, why = _rim_world(sc)
    if w is None:
        print(json.dumps({"skipped": why})); sys.exit()
    w.set_velocities([[v0, 0, 0, 0, v0 / r, 0]])
    tr = Trace(w, int(3.0 / DT))
    x = tr.P[:, 0, 0]
    rows.append({"past_mm": float((x + r - RIM_INNER).max() * 1e3), "z_err_mm": abs(float(tr.P[-1, 0, 2]) - z_rest) * 1e3,
                 "v_end_mm_s": float(np.linalg.norm(tr.V[-1, 0, :3]) * 1e3), "rebound_mm": float((x.max() - x[-1]) * 1e3)})
summ = {key: {"median": statistics.median(r_[key] for r_ in rows), "max": max(r_[key] for r_ in rows)} for key in rows[0]}
print(json.dumps({"native": hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8], "n": n,
                  "summary": summ, "pass_count": sum(r_["past_mm"] <= 0.1 and r_["z_err_mm"] <= 0.1 and r_["v_end_mm_s"] <= 28 for r_ in rows),
                  "runs": rows}))
