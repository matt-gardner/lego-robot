"""Work-energy push gate (coordinator): two exact ledger checks on the ramped 20 mm/s push_pile_v4_0001 replay.
  (1) whole system: over each window, Delta(KE + PE) of all pile parts <= work done on the pile by the arm (rows
      whose partner is an arm link) + tol. Body-body rows can only dissipate in aggregate; anything else is a pump.
  (2) static bodies: over each window, the net work done on every part by static partners (table, rim, fixed env)
      is <= tol (a static support cannot add energy).
Windows: pass 1 replays the whole push sampling every 5 ticks and picks the K ticks of highest part KE (distinct
parts) plus the system-KE peak; pass 2 replays again with the impulse ledger on in [peak - LEAD, peak + TAIL].
Work per row uses energy_balance.py's exact form W = J . v_avg + M_COM . w_avg (velocities() = COM + world spin).
tol = 1 nJ per window (ledger closure is ~1e-11 J per 200 ticks; position corrections are reported separately)."""
import json, os
import numpy as np
from lp_scene import quat_rot

G = 9.81
LEAD, TAIL, K, TOL = 200, 20, 4, 1e-9


def _replay(fx, on_tick):
    import legophys
    ramp = fx["ramp"]
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) for p in fx["parts"]]   # 1-based ids
    tick, prev = 0, None
    for i, (g, ticks) in enumerate(fx["schedule"]):
        g = np.asarray(g, float)
        if i == 0:
            w.control(list(map(float, g))); w.step(ticks); tick += ticks; prev = g
            on_tick(w, ids, tick, "settled"); continue
        ramped = i >= ramp["from_segment"]
        for k in range(1, ticks + 1):
            if ramped and k <= ramp["ticks"]:
                w.control(list(map(float, prev + (g - prev) * (k / ramp["ticks"]))))
            elif k == 1 or (ramped and k == ramp["ticks"] + 1):
                w.control(list(map(float, g)))
            if on_tick(w, ids, tick + 1, "pre") == "stop":
                return
            w.step(1); tick += 1
            if on_tick(w, ids, tick, "post") == "stop":
                return
        prev = g


def gate(fixture_path):
    fx = json.load(open(fixture_path))
    names = [p["manifest"]["part_id"] for p in fx["parts"]]
    st = {}

    def mass(w, ids):
        if "M" not in st:
            mp = {r["id"]: r for r in w.body_mass_properties()}
            st["M"] = np.array([mp[b]["mass_kg"] for b in ids]); st["C"] = [np.asarray(mp[b]["center_of_mass_m"]) for b in ids]
            st["I"] = [np.asarray(mp[b]["tensor_kg_m2"]).reshape(3, 3) for b in ids]

    def energies(w, ids):
        P = np.asarray(w.poses()); V = np.asarray(w.velocities()); out = []
        for k, b in enumerate(ids):
            R = np.asarray(quat_rot(P[b - 1, 3:7])); v = V[b - 1, :3]; om = V[b - 1, 3:]
            com = P[b - 1, :3] + R @ st["C"][k]
            out.append((0.5 * st["M"][k] * v @ v + 0.5 * om @ (R @ st["I"][k] @ R.T) @ om, st["M"][k] * G * com[2], com, v, om))
        return out

    # pass 1: peaks
    ke_hist = []

    def p1(w, ids, tick, ph):
        if ph == "settled":
            mass(w, ids); return
        if ph == "post" and tick % 5 == 0:
            ke_hist.append((tick, [e[0] for e in energies(w, ids)]))
    _replay(fx, p1)
    T = np.array([t for t, _ in ke_hist]); KE = np.array([k for _, k in ke_hist])
    wins, used = [], set()
    for j in np.argsort(-KE.max(0)):
        if len(used) >= K:
            break
        used.add(int(j)); wins.append(int(T[int(KE[:, j].argmax())]))
    wins.append(int(T[int(KE.sum(1).argmax())]))
    wins = sorted(set(wins))
    spans = [(max(1, t - LEAD), t + TAIL) for t in wins]
    T_end = max(b for _, b in spans)
    # pass 2: ledger in the windows
    acc = {s: {"dE": 0.0, "W_arm": 0.0, "W_static": np.zeros(len(names)), "res": np.zeros(len(names))} for s in spans}
    cur = {}

    def p2(w, ids, tick, ph):
        live = [s for s in spans if s[0] < tick <= s[1]]
        if ph == "settled":
            return
        if ph == "pre":
            if live:
                w.configure_impulse_ledger(True)
                cur["e0"] = energies(w, ids)
            return
        if live and "e0" in cur:
            e1 = energies(w, ids); e0 = cur.pop("e0")
            dE = sum((a[0] + a[1]) - (b[0] + b[1]) for a, b in zip(e1, e0))
            W_arm, W_st, res = 0.0, np.zeros(len(names)), np.zeros(len(names))
            dt = w.dt
            for k, b in enumerate(ids):
                va = (e0[k][3] + e1[k][3]) / 2; oa = (e0[k][4] + e1[k][4]) / 2
                W_rows = 0.0
                for r in w.impulse_ledger(b)["last_native_interval"].get("pairs", []):
                    on_b = r["b"]["body_id"] == b
                    other = r["a"] if on_b else r["b"]
                    sgn = 1.0 if on_b else -1.0
                    J = sgn * np.asarray(r["impulse_on_b_world_ns"], float)
                    M = np.asarray(r["moment_on_b_about_reference_world_nms"] if on_b else r["moment_on_a_about_reference_world_nms"], float)
                    Wr = float(J @ va + M @ oa); W_rows += Wr
                    if other.get("kind") == "arm":
                        W_arm += Wr
                    elif other.get("kind") == "static":
                        W_st[k] += Wr
                # ledger closure residual of this part this tick: dKE - sum(row work) - gravity work
                Wg = -st["M"][k] * G * va[2] * dt
                res[k] = (e1[k][0] - e0[k][0]) - W_rows - Wg
            for s in live:
                acc[s]["dE"] += dE; acc[s]["W_arm"] += W_arm; acc[s]["W_static"] += W_st; acc[s]["res"] += res
        if tick >= T_end:
            return "stop"
    _replay(fx, p2)
    rows, worst_sys, worst_st = [], -np.inf, (-np.inf, None, None, None)
    for s in spans:
        a = acc[s]; excess = a["dE"] - a["W_arm"]; tol_sys = abs(float(a["res"].sum()))
        margin = a["W_static"] - np.abs(a["res"])          # > 0 = static work above the part's own closure residual
        j = int(margin.argmax())
        rows.append({"window_ticks": list(s), "dE_uJ": a["dE"] * 1e6, "W_arm_uJ": a["W_arm"] * 1e6,
                     "system_excess_uJ": excess * 1e6, "system_residual_uJ": tol_sys * 1e6,
                     "max_static_part": names[j], "static_work_uJ": float(a["W_static"][j]) * 1e6,
                     "static_part_residual_uJ": float(abs(a["res"][j])) * 1e6,
                     "all_static_over_residual": [(names[k], round(float(a["W_static"][k]) * 1e6, 6), round(float(abs(a["res"][k])) * 1e6, 6))
                                                  for k in np.nonzero(margin > 0)[0]]})
        worst_sys = max(worst_sys, excess - tol_sys)
        if margin[j] > worst_st[0]:
            worst_st = (float(margin[j]), names[j], list(s), (float(a["W_static"][j]), float(abs(a["res"][j]))))
    ok = worst_sys <= 0 and worst_st[0] <= 0
    return ok, float(max(worst_sys, worst_st[0])), {"windows": rows, "worst_system_excess_minus_residual_uJ": worst_sys * 1e6,
                                                     "worst_static_margin_uJ": worst_st[0] * 1e6, "worst_static_part": worst_st[1],
                                                     "worst_static_window": worst_st[2],
                                                     "worst_static_work_and_residual_uJ": [x * 1e6 for x in worst_st[3]]}
