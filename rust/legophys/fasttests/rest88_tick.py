"""rest88 (bench.py: s203 tick-14000 pile cold from poses) single-tick inspection of one body (run from fasttests dir).
usage: rest88_tick.py BODY TICK_FROM TICK_TO
Per tick in range: body velocity / spin before and after, COM height, and every loaded table/pile solver row of
BODY with step-start gap > 5 um (gap, Jn, rigid-rate vn before/after at the application point), plus the minimum
fresh contact distance of BODY to the table from world.current_contacts() after the step."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import legophys
from frozen import load_state
from lp_scene import Scene
B, TA, TB = map(int, sys.argv[1:4])
st = load_state(f"{HERE}/states/s203_tick14000.json")
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
w.configure_impulse_ledger(True)
com = {r["id"]: np.asarray(r["center_of_mass_m"], float) for r in w.body_mass_properties()}
mass = {r["id"]: float(r["mass_kg"]) for r in w.body_mass_properties()}
def R(q):
    w_, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                     [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                     [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])
def pv(P, V, bid, pt):
    if bid == 0:
        return np.zeros(3)
    p = P[bid - 1]; c = p[:3] + R(p[3:7]) @ com[bid]
    return V[bid - 1][:3] + np.cross(V[bid - 1][3:], pt - c)
printed_cc = False
for t in range(1, TB + 1):
    P0, V0 = np.asarray(w.poses()), np.asarray(w.velocities())
    w.step(1)
    if t < TA:
        continue
    P1, V1 = np.asarray(w.poses()), np.asarray(w.velocities())
    c1 = P1[B - 1][:3] + R(P1[B - 1][3:7]) @ com[B]
    print(f"tick {t}: b{B} m {mass[B]*1e3:.3f} g v_before {np.round(V0[B-1][:3]*1e3, 2).tolist()} mm/s w_before {np.round(V0[B-1][3:], 2).tolist()} "
          f"v_after {np.round(V1[B-1][:3]*1e3, 2).tolist()} w_after {np.round(V1[B-1][3:], 2).tolist()} com_z {c1[2]*1e3:.3f} mm")
    L = w.impulse_ledger()["last_native_interval"]
    for r in L.get("pairs", []):
        a, b = r["a"].get("body_id") or 0, r["b"].get("body_id") or 0
        if B not in (a, b) or r["phase"] != "solver_final" or r["producer"] == "pile_rolling_resistance":
            continue
        n = np.asarray(r["normal_world"], float); jn = float(np.asarray(r["normal_impulse_on_b_world_ns"]) @ n)
        gap = float(r["signed_gap_m"])
        if jn <= 0 or gap <= 5e-6:
            continue
        pt = np.asarray(r["application_point_world_m"], float)
        vn0 = (pv(P0, V0, b, pt) - pv(P0, V0, a, pt)) @ n; vn1 = (pv(P1, V1, b, pt) - pv(P1, V1, a, pt)) @ n
        print(f"   row {a}-{b} sub {r['a'].get('subshape_id')}/{r['b'].get('subshape_id')} spec {r['speculative']} gap_um {gap*1e6:.2f} "
              f"Jn {jn:.3e} ({jn/(mass[B]*9.81*w.dt):.1f} x weight*dt) vn_before {vn0*1e3:.2f} vn_after {vn1*1e3:.2f} mm/s n {np.round(n, 3).tolist()}")
    if not printed_cc:
        cc = w.current_contacts()
        print("   current_contacts sample:", json.dumps(cc[:1], default=str)[:600]); printed_cc = True
    cc = w.current_contacts()
    mine = [c for c in cc if isinstance(c, dict) and B in (c.get("a"), c.get("b"), c.get("body_a"), c.get("body_b"))]
    if mine:
        print("   fresh contacts of b%d:" % B, json.dumps(mine[:6], default=str)[:700])
