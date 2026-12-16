"""Per-tick impulse-ledger summary for one body from a triage state (legophys cold, local subset).
usage: ledger_probe.py STATE PLAN_INDEX TICK_FROM TICK_TO"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
from lp_scene import Scene

S = json.load(open(sys.argv[1])); bi = int(sys.argv[2]); t0, t1 = int(sys.argv[3]), int(sys.argv[4])
xy = np.array([b["pose_xyz_wxyz"][:2] for b in S["bodies"]])
ci = int(os.environ.get("CENTER", bi))
sub = [k for k in range(len(S["bodies"])) if np.linalg.norm(xy[k] - xy[ci]) < 0.15]
si = sub.index(bi); sb = [S["bodies"][k] for k in sub]
sc = Scene()
for x in sb:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); w.set_velocities([b["vel"] for b in sb])
w.configure_impulse_ledger(True)
w.step(t0 - 1)
me = si + 1
for t in range(t0, t1 + 1):
    w.step(1)
    L = w.impulse_ledger(me)
    names = L["body_names"]
    agg = {}
    for r in L["last_native_interval"]["pairs"]:
        o = r["a"] if r["b"]["body_id"] == me else r["b"]
        sgn = 1 if r["b"]["body_id"] == me else -1
        k = ("table" if o["body_id"] == 0 else names[o["body_id"] - 1], r["speculative"])
        J = sgn * np.array(r["impulse_on_b_world_ns"]); Jt = sgn * np.array(r["tangent_impulse_on_b_world_ns"])
        a = agg.setdefault(k, {"n": 0, "J": np.zeros(3), "Jt": np.zeros(3), "gap_mm": []})
        a["n"] += 1; a["J"] += J; a["Jt"] += Jt; a["gap_mm"].append(round(r["signed_gap_m"] * 1e3, 2))
    pc = [c for c in L["last_native_interval"].get("pose_corrections", [])]
    v = np.asarray(w.velocities())[si]
    print(t, "v", v[:3].round(3).tolist(), "|w|", round(float(np.linalg.norm(v[3:])), 1), "pose_corr", len(pc))
    for k, a in agg.items():
        print("   ", k, "rows", a["n"], "J", a["J"].round(5).tolist(), "Jt", a["Jt"].round(5).tolist(),
              "gaps", sorted(a["gap_mm"])[:4])
    for c in pc[:3]:
        print("    corr", json.dumps(c)[:300])
