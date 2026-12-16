"""s203_wedge_3005p07 extracted scene: rows of each pair. usage: s203_rows.py WHEELDIR [ticks]"""
import os, sys
sys.path.insert(0, sys.argv[1])
FT = "/workspace/wt-ft-suite3/rust/legophys/fasttests"
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state, extract
st = load_state(f"{FT}/states/s203_tick14000.json")
sc, ids, frozen = extract(st, [21], radius=0.003)
w = sc.build()
print("ids", ids, "n bodies", len(sc.items))
T = int(sys.argv[2]) if len(sys.argv) > 2 else 1
w.step(T)
print("methods", w.solver_contact_methods())
for r in w.cached_pile_contact_geometry():
    if r["signed_gap_m"] < 1e-3:
        print(r["pair"], r["subshapes"], np.round(r["normal_body1"], 3).tolist(), np.round(np.array(r["point_body1_m"]) * 1e3, 2).tolist(),
              "gap %.4f imp %.2e %s" % (r["signed_gap_m"] * 1e3, np.linalg.norm(r["solver_impulse_world_ns"]), r["solver_eligible"]))
