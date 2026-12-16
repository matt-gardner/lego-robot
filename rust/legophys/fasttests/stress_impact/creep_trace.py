"""Creep mechanism probe: whole pile cold, step T0 ticks, then over W ticks accumulate per-pair impulses on body
TARGET (ledger), the producer method of each pair, row counts/gaps, and the body's mean velocity/spin.
usage: creep_trace.py STATE TARGET [T0=500] [W=50]"""
import json, sys, collections
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
from lp_scene import Scene, DT
S = json.load(open(sys.argv[1])); ti = int(sys.argv[2])
T0 = int(sys.argv[3]) if len(sys.argv) > 3 else 500; W = int(sys.argv[4]) if len(sys.argv) > 4 else 50
sc = Scene()
for x in S["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); w.set_velocities([b["vel"] for b in S["bodies"]])
w.step(T0)
w.configure_impulse_ledger(True)
me = ti + 1
names = [p["name"] for p in w.body_mass_properties()]
P0 = np.asarray(w.poses())[ti].copy()
agg = collections.defaultdict(lambda: {"J": np.zeros(3), "Jn": 0.0, "Jt": np.zeros(3), "rows": 0, "gaps": [], "spec": 0, "normals": []})
V = []
for t in range(W):
    w.step(1)
    meth = {(a, b): m for a, b, m in w.solver_contact_methods()}
    L = w.impulse_ledger(me)["last_native_interval"]
    for r in L["pairs"]:
        a, b = r["a"]["body_id"], r["b"]["body_id"]
        o = a if b == me else b; sg = 1 if b == me else -1
        k = ("table" if o == 0 else names[o - 1], meth.get((min(a, b), max(a, b)), r["producer"]), r["phase"])
        g = agg[k]; J = sg * np.array(r["impulse_on_b_world_ns"])
        g["J"] += J; g["Jn"] += float(np.dot(J, sg * np.array(r["normal_world"]))); g["Jt"] += sg * np.array(r["tangent_impulse_on_b_world_ns"])
        g["rows"] += 1; g["gaps"].append(r["signed_gap_m"] * 1e3); g["spec"] += int(r["speculative"])
        g["normals"].append(sg * np.array(r["normal_world"]))
    V.append(np.asarray(w.velocities())[ti])
V = np.array(V); P1 = np.asarray(w.poses())[ti]
print("target", names[ti], "drift over", W, "ticks (mm):", np.round((P1[:3] - P0[:3]) * 1e3, 4).tolist(),
      "mean v (mm/s)", np.round(V[:, :3].mean(0) * 1e3, 3).tolist(), "mean w (rad/s)", np.round(V[:, 3:].mean(0), 4).tolist())
for k, g in sorted(agg.items(), key=lambda kv: -np.linalg.norm(kv[1]["J"])):
    n = np.mean(g["normals"], axis=0)
    print(k, "rows/tick %.1f" % (g["rows"] / W), "spec %d" % g["spec"], "J/tick mNs", np.round(g["J"] / W * 1e3, 4).tolist(),
          "Jt/tick", np.round(g["Jt"] / W * 1e3, 4).tolist(), "gap mm min/max %.4f/%.4f" % (min(g["gaps"]), max(g["gaps"])),
          "mean n", np.round(n, 3).tolist())
pc = w.impulse_ledger(me)["last_native_interval"].get("pose_corrections", [])
print("pose corrections last tick:", [json.dumps(c)[:200] for c in pc][:3])
