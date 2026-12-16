"""Cold continuation from pile.json final poses+velocities (no snapshot load). usage (fasttests dir):
cold_continue.py ATTEMPT [TICKS=1000] -> per-body path in 1st/2nd half, worst bodies."""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
from lp_scene import Scene
att = sys.argv[1]
T = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
pj = json.load(open(os.path.join(att, "pile.json")))
pieces = os.path.join(os.path.dirname(att), "pieces")
sc = Scene()
for p, ps in zip(pj["plan"], pj["final_poses_xyzwxyz"]):
    sc.add(json.load(open(os.path.join(pieces, p["part_id"] + ".json"))), ps[:3], ps[3:])
w = sc.build()
for g in pj.get("static_geometry", []):
    w.add_static_box(g["pos"], g["half_size"], g["quat"], None)
nb = len(np.asarray(w.poses()))
V = pj["final_velocities"]
off = nb - len(V)
vel = [[0.] * 6] * off + [list(v) for v in V]
w.set_velocities(vel)
P = [np.asarray(w.poses())[:, :3]]
for _ in range(T):
    w.step(1); P.append(np.asarray(w.poses())[:, :3])
P = np.array(P)
step = np.linalg.norm(np.diff(P, axis=0), axis=2)
h = T // 2
p1, p2 = step[:h].sum(0), step[h:].sum(0)
top = np.argsort(-p2)[:5]
print("bodies", nb, "vel_offset", off, "s1_worst %.4f mm" % (p1.max() * 1e3),
      "s2_worst %.4f mm body %d" % (p2.max() * 1e3, p2.argmax()),
      "top", [(int(i), round(float(p2[i] * 1e3), 4)) for i in top])
