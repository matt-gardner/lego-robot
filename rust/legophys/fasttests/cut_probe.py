"""Minimal cut for a whole-pile mover: free = mover + k-hop contact partners, frozen ring, cold with velocities.
usage: python cut_probe.py STATE BODY"""
import json, sys, os
sys.path.insert(0, "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests")
import numpy as np
from lp_scene import Scene
from frozen import extract, load_state
st = load_state(sys.argv[1]); tb = int(sys.argv[2])
sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); w.set_velocities([x["vel"] for x in st["bodies"]]); w.step(1)
pairs = [tuple(r["pair"]) for r in w.cached_pile_contact_geometry() if r["solver_eligible"]]
def hop(s):
    return s | {x for a, b in pairs if a in s or b in s for x in (a, b) if x}
for k in (0, 1, 2, 3):
    free = {tb}
    for _ in range(k):
        free = hop(free)
    ring = hop(free) - free
    c, ids, fz = extract(st, [tb], frozen=sorted(ring), dynamic=sorted(free - {tb}), keep_velocity=True)
    ww = c.build(); ww.set_velocities(c.velocities)
    i = ids[tb]; X = []
    for _ in range(40):
        ww.step(25); X.append(np.asarray(ww.poses())[i, :3])
    X = np.array(X); m = float(np.linalg.norm(X[20:] - X[19], axis=1).max() * 1e3)
    print(json.dumps({"k": k, "free": sorted(free), "frozen": len(ring), "mover_2nd_s_mm": round(m, 3)}), flush=True)
