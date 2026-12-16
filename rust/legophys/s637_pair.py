"""s637 3497<->u9386: cold-query overlap vs solver rows. usage: s637_pair.py WHEELDIR [ticks]"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
FT = "/workspace/wt-ft-suite3/rust/legophys/fasttests"
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state
from lp_scene import Scene
st = load_state(os.path.join(FT, "states", "c80b4_end_seed_00637.json"))
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
w.set_velocities([b["vel"] for b in st["bodies"]])
print([(i, b.get("part_id", "?")) for i, b in enumerate(st["bodies"]) if i in (28, 29, 33, 34)])
T = int(sys.argv[2]) if len(sys.argv) > 2 else 3
for t in range(T):
    w.step(1)
    cold = [(a, c, g) for a, c, g in w.current_contacts() if {a, c} == {29, 34}]
    print("tick", t + 1, "cold", [(a, c, round(g * 1e3, 3)) for a, c, g in cold])
    print("  methods", [m for m in w.solver_contact_methods() if set(m[:2]) == {29, 34} or set(m[:2]) == {28, 33}])
    for r in w.cached_pile_contact_geometry():
        if set(r["pair"]) in ({29, 34}, {28, 33}):
            print("   ", r["pair"], r["subshapes"], np.round(r["normal_body1"], 3).tolist(),
                  "gap_mm %.4f" % (r["signed_gap_m"] * 1e3), "imp %.2e" % np.linalg.norm(r["solver_impulse_world_ns"]),
                  r["solver_eligible"])
for name in ("current_contacts_with_methods",):
    print([c for c in getattr(w, name)() if {c[0], c[1]} == {29, 34}])
