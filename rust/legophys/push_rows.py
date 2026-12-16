"""Rows/impulses on engine body B during the launch step of push_pile_v4_0001 (fasttests dir).
usage: push_rows.py TICK_AFTER B"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
T, B = int(sys.argv[1]), int(sys.argv[2])
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s.json")))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
tick = 0
for i, (g, ticks) in enumerate(fx["schedule"]):
    w.control(list(map(float, g)))
    n = min(ticks, T - 1 - tick)
    if n > 0:
        w.step(n); tick += n
    if tick >= T - 1:
        break
print("at tick", tick, "arm contacts before step:", [str(c)[:160] for c in (w.current_arm_contacts() or [])][:10])
print("arm depth mm", w.arm_depth() * 1e3)
w.step(1); tick += 1
print("after step", tick, "v", np.round(np.asarray(w.velocities())[B - 1], 4).tolist())
print("arm contacts after:", [str(c)[:160] for c in (w.current_arm_contacts() or [])][:10])
rows = []
for c in w.cached_pile_contact_geometry():
    c = json.loads(c) if isinstance(c, str) else c
    if B in c["pair"]:
        imp = np.asarray(c["solver_impulse_world_ns"])
        rows.append((float(np.linalg.norm(imp)), c["pair"], c["subshapes"], np.round(c["normal_body1"], 3).tolist(), round(c["signed_gap_m"] * 1e3, 4), np.round(imp, 5).tolist(), c.get("solver_eligible"), c.get("method", c.get("producer"))))
rows.sort(key=lambda r: -r[0])
print("rows on body", B, "(|impulse| N s, pair, leaves, n1, gap mm, impulse, eligible, method):")
for r in rows[:14]:
    print("  ", r)
print("keys available:", sorted(c.keys()) if rows else None)
