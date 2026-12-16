"""Overlap-at-rest probe (coordinator, v13 s1133): cold rebuild of a portable state, report the 5 deepest contact pairs
(names, depth mm) at t0 and after 2 s, plus the worst mover. Run with each build's python.
usage: python overlap_probe.py STATE.json"""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legophys
from lp_scene import Scene
from scenes import load_state, apply_static_boxes
st = load_state(sys.argv[1])
names = ["table"] + [b["name"] for b in st["bodies"]]
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build(); apply_static_boxes(w, st)
w.set_velocities([b["vel"] for b in st["bodies"]])


def deepest():
    c = sorted(w.current_contacts(), key=lambda t: t[2])[:5]
    return [(names[a] if a < len(names) else f"static{a}", names[b] if b < len(names) else f"static{b}", round(-d * 1e3, 4)) for a, b, d in c]


out = {"native": hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8], "t0": None}
w.step(1); out["t0"] = deepest()
P0 = np.asarray(w.poses())[:, :3]
w.step(499); P1 = np.asarray(w.poses())[:, :3]
w.step(500); P2 = np.asarray(w.poses())[:, :3]
out["t2s"] = deepest()
mv = np.linalg.norm(P2 - P1, axis=1) * 1e3
out["worst_mover_2nd_s"] = (names[int(mv.argmax()) + 1], float(mv.max()))
out["total_drift_mm_of_deepest_body"] = None
print(json.dumps(out))
