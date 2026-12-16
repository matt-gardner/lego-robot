"""Impulse ledger (arm coupled + pile rows) on engine body B over the step ending at TICK,
push_pile_v4_0001 (run from fasttests dir).  usage: arm_ledger.py TICK B"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
T, B = int(sys.argv[1]), int(sys.argv[2])
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s.json")))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
for p in fx["parts"]:
    w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
tick = 0
for g, ticks in fx["schedule"]:
    w.control(list(map(float, g)))
    n = min(ticks, T - 1 - tick)
    if n > 0:
        w.step(n); tick += n
    if tick >= T - 1:
        break
w.configure_impulse_ledger(True)
av0 = np.asarray(w.arm_velocities())
w.step(1); tick += 1
print("link 4 velocity before / after step [units as arm_velocities]:", np.round(av0[4], 4).tolist(), np.round(np.asarray(w.arm_velocities())[4], 4).tolist())
L = w.impulse_ledger(B)
last = L["last_native_interval"]
print("tick", tick, "v", np.round(np.asarray(w.velocities())[B - 1], 4).tolist())
print("top-level keys:", sorted(last.keys()))
pairs = last.get("pairs", [])
print(len(pairs), "pair entries on body", B)
for r in pairs[:1]:
    print("entry keys:", sorted(r.keys()))
def mag(r):
    return float(np.linalg.norm(np.asarray(r["impulse_on_b_world_ns"], float)))
pairs.sort(key=lambda r: -mag(r))
def end(e):
    return f'{e["kind"]}:{e["link_id"] if e["kind"] == "arm" else e["body_id"]}/{e["subshape_id"]}'
tot = {}
for r in pairs:
    j = np.asarray(r["impulse_on_b_world_ns"], float) * (1 if r["b"]["body_id"] == B else -1)
    key = "arm" if "arm" in (r["a"]["kind"], r["b"]["kind"]) else "pile"
    tot[key] = tot.get(key, 0) + j
    if mag(r) > 0:
        print(f'{end(r["a"]):>14} -> {end(r["b"]):<12} |J| {mag(r):.3e}  J_on_B {np.round(j, 7).tolist()}  gap_mm {r["signed_gap_m"]*1e3:.5f}  n {np.round(r["normal_world"], 3).tolist()}  pt {np.round(r["application_point_world_m"], 7).tolist()}  {r["producer"]}/{r["phase"]}')
for k, v in tot.items():
    print("sum on body", B, k, np.round(v, 7).tolist())
print("missing_producers:", last.get("missing_producers"))
