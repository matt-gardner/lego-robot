"""Trace one fz record in the gravity+support scene: per tick A/B velocity, the pair's rows (count, max depth,
impulse sum), A's table rows, and kinetic energy. usage: fztrace.py RECORDS.jsonl TRIAL LEAFA LEAFB [TICKS]"""
import json, os, sys
import numpy as np
args = sys.argv[1:]
sys.argv = sys.argv[:1] + ["0", "0", "/dev/null"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fz.py")).read().split("out = open(OUT")[0])
r = [json.loads(l) for l in open(args[0]) if json.loads(l)["trial"] == int(args[1]) and json.loads(l)["leafA"] == int(args[2]) and json.loads(l)["leafB"] == int(args[3])][0]
T = int(args[4]) if len(args) > 4 else 20
for p in (r["A"], r["B"]):
    if p not in TXT: TXT[p] = open(find(p)).read(); MAN[p] = json.loads(TXT[p])
probe = legophys.World.from_catalog_part(TXT[r["B"]], xyz=[0, 0, 0.5], wxyz=[1, 0, 0, 0])
lo = np.array(probe.body_mass_properties()[0]["collision_bounds_m"][0]); tc, th, _ = probe.table_extents()
dz = (tc[2] + th[2]) - lo[2] - 0.5 + 1e-5
w = legophys.World.from_catalog_part(TXT[r["A"]], xyz=(np.array(r["xyz"]) + [0, 0, dz]).tolist(), wxyz=r["wxyz"])
w.add_catalog_part(TXT[r["B"]], [0, 0, 0.5 + dz], [1, 0, 0, 0])
w.set_velocities([[0] * 6, [0] * 6])
mp = w.body_mass_properties(); m = np.array([p["mass_kg"] for p in mp])
P0 = np.asarray(w.poses())
for t in range(T):
    w.step(1)
    V = np.asarray(w.velocities()); P = np.asarray(w.poses())
    rows = w.cached_pile_contact_geometry()
    pr = [c for c in rows if sorted(c["pair"]) == [1, 2] and c["solver_eligible"]]
    tr = [c for c in rows if sorted(c["pair"]) == [0, 1] and c["solver_eligible"]]
    J = sum(np.linalg.norm(c["solver_impulse_world_ns"]) for c in pr); Jt = sum(np.linalg.norm(c["solver_impulse_world_ns"]) for c in tr)
    ke = 0.5 * float((m * (V[:, :3] ** 2).sum(1)).sum())
    print(f"t {t+1} A v {np.linalg.norm(V[0,:3]):.4f} m/s w {np.linalg.norm(V[0,3:]):.2f} dA {1e3*np.linalg.norm(P[0,:3]-P0[0,:3]):.3f} mm | B v {np.linalg.norm(V[1,:3]):.4f} | pair rows {len(pr)} maxdepth {max([-c['signed_gap_m']*1e3 for c in pr] or [0]):.3f} J {J:.2e} | A-table rows {len(tr)} J {Jt:.2e} | KE {ke:.2e} J", flush=True)
