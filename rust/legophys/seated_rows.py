"""Seated 3003-on-3003 (flat table): every eligible pair row with leaf kinds, gap, normal (bottom frame),
and solver method. Which leaf pairs produce tilted (~45 deg) stud/tube rows?
usage (fasttests dir): python seated_rows.py [ticks=5] [dx_mm=0]"""
import sys, os, json, math
sys.path.insert(0, os.getcwd())
import numpy as np
from scenes import catalog, bounds_z, TABLE_Z, quat_rot
from lp_scene import Scene
T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
dx = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
m = catalog("3003"); b = bounds_z(m); z0 = TABLE_Z - b[0, 2]
man = json.loads(m) if isinstance(m, str) else m
shapes = man["shapes"]
def desc(k):
    s = shapes[k]; c = s.get("center") or s.get("xyz") or s.get("pos")
    return f"{k}:{s['kind']}" + (f"@{np.round(np.array(c)*1e3,2).tolist()}" if c is not None else "")
sc = Scene(); sc.add(m, [0, 0, z0]); sc.add(m, [dx * 1e-3, 0, z0 + 0.0096])
w = sc.build()
w.step(T)
P = np.array(w.poses()); R = quat_rot(P[0, 3:]).T
meth = {}
try:
    for r in w.solver_contact_methods():
        meth.setdefault(tuple(r.get("pair", ())), []).append(r)
except Exception as e:
    print("methods unavailable", e)
rows = [r for r in w.cached_pile_contact_geometry() if set(r["pair"]) == {1, 2} and r["solver_eligible"]]
print("leaf kinds:", [desc(k) for k in range(len(shapes))])
print("rows", len(rows), "keys", sorted(rows[0].keys()) if rows else None)
agg = {}
for r in rows:
    n = R @ np.array(r["normal_body1"])
    ang = math.degrees(math.acos(min(1, abs(n[2]))))
    key = tuple(r["subshapes"])
    agg.setdefault(key, []).append((round(r["signed_gap_m"] * 1e6, 2), round(ang, 1), np.round(n, 3).tolist(),
                                    round(float(np.linalg.norm(r.get("solver_impulse_world_ns") or [0, 0, 0])) * 1e6, 3)))
for key, v in sorted(agg.items()):
    a, bb = key
    tilted = [x for x in v if 10 < x[1] < 80]
    print(f"pair1 leaf {desc(a)} vs pair2 leaf {desc(bb)}: {len(v)} rows, tilted {len(tilted)}  e.g. {v[:3]}")
