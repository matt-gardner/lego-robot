"""Complementarity check of the rows on one body over one step of the ramped push_pile replay (fasttests dir).
usage: row_complementarity.py TICK BODY
For every ledger row on BODY: J_n (normal impulse on BODY along the row normal pointing into BODY), the material
normal velocity of BODY at the application point before and after the step (relative to the partner's material
velocity there, for pile partners), and the row's work J.v_avg. With e = 0 a converged contact has
J_n > 0 => v_n_after ~ 0 (up to the depth-recovery bias); J_n > 0 with v_n_after >> 0 does positive work."""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
T, B = int(sys.argv[1]), int(sys.argv[2])
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
ramp = fx["ramp"]
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
for p in fx["parts"]:
    w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
mp = {r["id"]: r for r in w.body_mass_properties()}
def R(q):
    w_, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                     [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                     [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])
def snap():
    P, V = np.asarray(w.poses()), np.asarray(w.velocities())
    out = {}
    for i in range(1, len(P) + 1):
        c = P[i - 1][:3] + R(P[i - 1][3:7]) @ np.asarray(mp[i]["center_of_mass_m"], float)
        out[i] = (c, V[i - 1][:3].copy(), V[i - 1][3:].copy())
    return out
def vpt(s, i, p):
    if i == 0 or i is None:
        return np.zeros(3)
    c, v, o = s[i]
    return v + np.cross(o, p - c)
tick, prev = 0, None
for i, (g, ticks) in enumerate(fx["schedule"]):
    g = np.asarray(g, float)
    if i == 0:
        w.control(list(map(float, g))); w.step(ticks); tick += ticks; prev = g; continue
    ramped = i >= ramp["from_segment"]
    for k in range(1, ticks + 1):
        if ramped and k <= ramp["ticks"]:
            w.control(list(map(float, prev + (g - prev) * (k / ramp["ticks"]))))
        elif k == 1 or (ramped and k == ramp["ticks"] + 1):
            w.control(list(map(float, g)))
        if tick + 1 == T:
            w.configure_impulse_ledger(True)
            s0 = snap()
        w.step(1); tick += 1
        if tick == T:
            s1 = snap()
            last = w.impulse_ledger(B)["last_native_interval"]
            print(f"step {T}, body {B} ({mp[B]['name']}), dt {w.dt}")
            print(f"{'partner':>12} {'leaf':>5} {'producer/phase':<42} {'Jn_Ns':>10} {'Jt_Ns':>10} {'vn_bef':>8} {'vn_aft':>8} {'gap_um':>7} {'W_nJ':>9}")
            for r in last.get("pairs", []):
                mine = r["b"] if r["b"]["body_id"] == B else r["a"]
                other = r["a"] if mine is r["b"] else r["b"]
                sgn = 1.0 if mine is r["b"] else -1.0
                J = sgn * np.asarray(r["impulse_on_b_world_ns"], float)
                if not np.any(J):
                    continue
                n = sgn * np.asarray(r["normal_world"], float)      # into BODY
                p = np.asarray(r["application_point_world_m"], float)
                oid = other.get("body_id") if other["kind"] != "arm" else None
                vb = vpt(s0, B, p) - vpt(s0, oid, p); va = vpt(s1, B, p) - vpt(s1, oid, p)
                Jn = float(J @ n); Jt = float(np.linalg.norm(J - Jn * n))
                Wr = float(J @ ((vpt(s0, B, p) + vpt(s1, B, p)) / 2))
                name = ("table" if other["kind"] == "static" else f"b{oid}") if other["kind"] != "arm" else f"arm{other['link_id']}"
                print(f"{name:>12} {str(mine['subshape_id']):>5} {r['producer'] + '/' + r['phase']:<42} {Jn:>10.3e} {Jt:>10.3e} "
                      f"{float(vb @ n)*1e6:>8.4f} {float(va @ n)*1e6:>8.4f} {r['signed_gap_m']*1e6:>7.2f} {Wr*1e12:>9.3f}")
            print("(vn in um/s, relative to partner material, positive = separating from partner; W in pJ)")
            sys.exit(0)
    prev = g
