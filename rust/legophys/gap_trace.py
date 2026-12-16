"""Min signed gap (um) per tick of body B's eligible rows, cold rebuild. usage: gap_trace.py ATTEMPT BODY T"""
import json, os, sys
sys.path.insert(0, os.environ["FT"])
import numpy as np
from lp_scene import Scene
dd, i, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = json.load(open(os.path.join(dd, "pile.json")))
sc = Scene()
for pl, p in zip(d["plan"], d["final_poses_xyzwxyz"]):
    sc.add(json.load(open(os.path.join(dd, "..", "pieces", pl["part_id"] + ".json"))), p[:3], p[3:])
w = sc.build()
if os.environ.get("WARM"):
    w.set_velocities(d["final_velocities"])
mins = []
for t in range(T):
    w.step(1)
    g = [r["signed_gap_m"] * 1e6 for r in w.cached_pile_contact_geometry() if i + 1 in r["pair"] and r["solver_eligible"]]
    mins.append(min(g) if g else 0.0)
m = np.array(mins)
print(f"min gap um: overall {m.min():.2f}; ticks deeper than -5um: {(m < -5.0).sum()}/{T}; deeper than -8um: {(m < -8.0).sum()}")
