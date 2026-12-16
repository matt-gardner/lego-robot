"""Rows of one body (pair id, 1-based) in a cold rebuild of a generation attempt.
usage: attempt_rows.py WHEELDIR ATTEMPT_DIR BODY WARM TICKS [every]"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.environ.get("FT", "/workspace/wt-ft-suite3/rust/legophys/fasttests"))
import numpy as np
from lp_scene import Scene
dd, bid, warm, T = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
every = int(sys.argv[6]) if len(sys.argv) > 6 else 1
d = json.load(open(os.path.join(dd, "pile.json")))
sc = Scene()
mans = []
for pl, p in zip(d["plan"], d["final_poses_xyzwxyz"]):
    m = json.load(open(os.path.join(dd, "..", "pieces", pl["part_id"] + ".json")))
    mans.append(m)
    sc.add(m, p[:3], p[3:])
w = sc.build(); w.set_velocities(d["final_velocities"])
print("body", bid, mans[bid - 1]["part_id"])
w.step(warm)
for t in range(T):
    w.step(1)
    if (t + 1) % every:
        continue
    v = np.array(w.velocities())[bid - 1]
    meth = {tuple(sorted(m[:2])): m[2] for m in w.solver_contact_methods() if bid in m[:2]}
    print("tick %d v %s mm/s w %s" % (warm + t + 1, np.round(v[:3] * 1e3, 2), np.round(v[3:], 3)))
    for r in w.cached_pile_contact_geometry():
        if bid in r["pair"] and r["signed_gap_m"] < 1e-3:
            o = r["pair"][0] if r["pair"][1] == bid else r["pair"][1]
            print("   %s(%s) %s %s n %s p1 %s gap %.4f imp %.2e %s" % (o, mans[o - 1]["part_id"] if o else "table", r["subshapes"],
                  meth.get(tuple(sorted(r["pair"])), "?")[:12], np.round(r["normal_body1"], 3).tolist(),
                  np.round(np.array(r["point_body1_m"]) * 1e3, 2).tolist(),
                  r["signed_gap_m"] * 1e3, np.linalg.norm(r["solver_impulse_world_ns"]), r["solver_eligible"]))
