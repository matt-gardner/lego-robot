"""Rows/kinematics of one body in a fasttests pile state. usage: pile_body.py WHEELDIR STATE BODY(1-based pair id) WARM TICKS [every]"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
FT = os.environ.get("FT", "/workspace/wt-ft-suite3/rust/legophys/fasttests")
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state
from lp_scene import Scene
st = load_state(os.path.join(FT, "states", sys.argv[2]))
bid, warm, T = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
every = int(sys.argv[6]) if len(sys.argv) > 6 else 1
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
w.set_velocities([b["vel"] for b in st["bodies"]])
names = [json.load(open(b["manifest_path"]))["part_id"] for b in st["bodies"]]
print("body", bid, names[bid - 1])
w.step(warm)
for t in range(T):
    w.step(1)
    if (t + 1) % every:
        continue
    v = np.array(w.velocities())[bid - 1]
    meth = {tuple(sorted(m[:2])): m[2] for m in w.solver_contact_methods() if bid in m[:2]}
    print("tick %d v %s mm/s w %s" % (warm + t + 1, np.round(v[:3] * 1e3, 2), np.round(v[3:], 3)))
    for r in w.cached_pile_contact_geometry():
        if bid in r["pair"] and r["solver_eligible"]:
            o = r["pair"][0] if r["pair"][1] == bid else r["pair"][1]
            print("   %s(%s) %s %s n %s gap %.4f imp %.2e" % (o, names[o - 1] if o else "table", r["subshapes"],
                  meth.get(tuple(sorted(r["pair"])), "?")[:12], np.round(r["normal_body1"], 3).tolist(),
                  r["signed_gap_m"] * 1e3, np.linalg.norm(r["solver_impulse_world_ns"])))
