"""Contact history of the ejected part from a triage state (legophys cold, local subset as in triage_eject).
Prints, per tick around the peak 1-tick origin hspeed, the part's contacts (partner, method, gap mm) and its
velocity/spin. usage: contact_probe.py STATE PLAN_INDEX [T=0.3]"""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
from lp_scene import Scene, DT
import legophys

S = json.load(open(sys.argv[1])); bi = int(sys.argv[2]); T = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
xy = np.array([b["pose_xyz_wxyz"][:2] for b in S["bodies"]])
sub = [k for k in range(len(S["bodies"])) if np.linalg.norm(xy[k] - xy[bi]) < 0.15]
si = sub.index(bi); sb = [S["bodies"][k] for k in sub]
sc = Scene()
for x in sb:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); w.set_velocities([b["vel"] for b in sb])
names = [p["name"] for p in w.body_mass_properties()]
me = si + 1
hist = []
x0 = np.asarray(w.poses())[si][:3]
for t in range(int(T / DT)):
    w.step(1)
    P = np.asarray(w.poses())[si]; V = np.asarray(w.velocities())[si]
    rows = w.current_contacts_with_methods()
    mine = [(names[(r[1] if r[0] == me else r[0]) - 1] if (r[1] if r[0] == me else r[0]) else "table",
             r[3], round(r[2] * 1e3, 2)) for r in rows if me in (r[0], r[1])]
    hist.append({"tick": t + 1, "hs_origin": float(np.linalg.norm(P[:2] - x0[:2]) / DT), "v": V[:3].round(3).tolist(),
                 "w": V[3:].round(1).tolist(), "z": round(float(P[2]), 4), "contacts": mine})
    x0 = P[:3]
k = int(np.argmax([h["hs_origin"] for h in hist]))
print("part", names[si], "peak tick", hist[k]["tick"], "hs", round(hist[k]["hs_origin"], 3))
for h in hist[max(0, k - 12):k + 4]:
    print(h["tick"], round(h["hs_origin"], 3), "v", h["v"], "w", h["w"], "z", h["z"], h["contacts"][:6])
