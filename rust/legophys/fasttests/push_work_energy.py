"""Work-energy push gate (coordinator): two exact ledger checks on the ramped 20 mm/s push_pile_v4_0001 replay.
  (1) whole system: over each window, Delta(KE + PE) of all pile parts <= work done on the pile by the arm (rows
      whose partner is an arm link) + tol. Body-body rows can only dissipate in aggregate; anything else is a pump.
  (2) static bodies: over each window, the net work done on every part by static partners (table, rim, fixed env)
      is <= tol (a static support cannot add energy).
Windows: pass 1 replays the whole push sampling every 5 ticks and picks the K ticks of highest part KE (distinct
parts) plus the system-KE peak; pass 2 replays again with the impulse ledger on in [peak - LEAD, peak + TAIL].
Work per row uses energy_balance.py's exact form W = J . v_avg + M_COM . w_avg (velocities() = COM + world spin).
  (3) projection: W_proj = m g * sum(ledger pose_corrections COM z translation) per part (rotation corrections are
      about the COM: no PE). PE closure (PE1-PE0) - m g dz_int - W_proj is reported; dz_int = ledger integration_steps COM z
      displacement where the wheel records it, else symplectic Euler v_pos dt (v_pos = v+ - sum J_velocity_repair / m,
      matching A's energy_balance.py).
      Positive W_proj on a part with no moving partner (arm, or a body faster than MOVING_V) in the window fails.
tol = n_terms * eps_f64 * sum|terms| per check (floating-point summation bound of the terms; derived, not tuned)."""
import json, os
import numpy as np
from lp_scene import quat_rot

G = 9.81
LEAD, TAIL, K = 200, 20, 4
EPS = float(np.finfo(np.float64).eps)
MOVING_V = 1e-4   # m/s: a body partner faster than this counts as a moving partner for the W_proj check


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
    nP = len(names)
    acc = {s: {"dE": 0.0, "W_arm": 0.0, "W_static": np.zeros(nP), "res": np.zeros(nP),
               "st_n": np.zeros(nP), "st_abs": np.zeros(nP), "sys_n": 0.0, "sys_abs": 0.0,
               "W_proj": np.zeros(nP), "pj_n": np.zeros(nP), "pj_abs": np.zeros(nP),
               "moving_partner": np.zeros(nP, bool)} for s in spans}
    cur = {}
    pe_src = {"ledger": 0, "v_pos": 0}

    def p2(w, ids, tick, ph):
        live = [s for s in spans if s[0] < tick <= s[1]]
        if ph == "settled":
            return
        if ph == "pre":
            if live:
                w.configure_impulse_ledger(True, substeps=True)   # exact per-row work needs substep-resolved rows
                cur["e0"] = energies(w, ids)
            return
        if live and "e0" in cur:
            e1 = energies(w, ids); e0 = cur.pop("e0")
            dE = sum((a[0] + a[1]) - (b[0] + b[1]) for a, b in zip(e1, e0))
            W_arm, W_st, res = 0.0, np.zeros(nP), np.zeros(nP)
            st_n, st_abs, pj, pj_abs, mov = np.zeros(nP), np.zeros(nP), np.zeros(nP), np.zeros(nP), np.zeros(nP, bool)
            pe_cl = np.zeros(nP)
            sys_n, sys_abs = 0.0, 0.0
            dt = w.dt
            Vnow = np.asarray(w.velocities())
            for k, b in enumerate(ids):
                va = (e0[k][3] + e1[k][3]) / 2; oa = (e0[k][4] + e1[k][4]) / 2
                W_rows = 0.0; J_rep = np.zeros(3)
                led_b = w.impulse_ledger(b)["last_native_interval"]
                # Substep-resolved ledgers: a row applied in substep s works against that substep's solve
                # velocities (exact: m dv = sum J within one simultaneous solve); untagged rows use the tick average.
                sv = {}
                for x in led_b.get("body_velocities", []):
                    sv[(x["substep"], x["stage"])] = (np.asarray(x["velocity_world_mps"], float), np.asarray(x["spin_world_rad_s"], float))
                for r in led_b.get("pairs", []):
                    on_b = r["b"]["body_id"] == b
                    other = r["a"] if on_b else r["b"]
                    sgn = 1.0 if on_b else -1.0
                    J = sgn * np.asarray(r["impulse_on_b_world_ns"], float)
                    M = np.asarray(r["moment_on_b_about_reference_world_nms"] if on_b else r["moment_on_a_about_reference_world_nms"], float)
                    s = r.get("substep")
                    if s is not None and (s, "pre_solve") in sv:
                        (v0s, w0s), (v1s, w1s) = sv[(s, "pre_solve")], sv[(s, "post_solve")]
                        vr, orr = (v0s + v1s) / 2, (w0s + w1s) / 2
                    else:
                        vr, orr = va, oa
                    Wr = float(J @ vr + M @ orr); W_rows += Wr
                    if r.get("phase") == "velocity_repair":    # post-integration: not in the position update (A)
                        J_rep += J
                    # dot-product round-off scale: sum_j |J_j v_j| + |M_j w_j| (standard fl(x.y) bound), not |Wr|
                    Wa = float(np.abs(J) @ np.abs(vr) + np.abs(M) @ np.abs(orr))
                    kind = other.get("kind")
                    if kind == "arm":
                        W_arm += Wr; sys_n += 7; sys_abs += Wa; mov[k] = True
                    elif kind == "static":
                        W_st[k] += Wr; st_n[k] += 7; st_abs[k] += Wa   # 6-term dot + accumulation per row
                    else:
                        ob = other.get("body_id")
                        if ob is not None and 1 <= ob <= len(Vnow) and np.linalg.norm(Vnow[ob - 1, :3]) > MOVING_V:
                            mov[k] = True
                # ledger closure residual of this part this tick: dKE - sum(row work) - gravity work
                nsub = int(led_b.get("substeps", 1) or 1)
                if nsub > 1 and (0, "pre_gravity") in sv:
                    hs = dt / nsub
                    Wg = -st["M"][k] * G * hs * sum((sv[(s_, "pre_gravity")][0][2] + sv[(s_, "pre_solve")][0][2]) / 2 for s_ in range(nsub))
                else:
                    Wg = -st["M"][k] * G * va[2] * dt
                res[k] = (e1[k][0] - e0[k][0]) - W_rows - Wg
                # projection energy: m g * (COM z translation of this tick's ledger pose_corrections). Rotation
                # corrections are about the COM and do not change PE. The integrator is symplectic Euler
                # (dz = v+ dt), so the PE side books gravity as m g v+_z dt; the KE side keeps v_avg (impulse work).
                led = led_b
                pcs = led.get("pose_corrections", [])
                pj[k] = st["M"][k] * G * sum(float(pc["com_translation_world_m"][2]) for pc in pcs)
                ist = led.get("integration_steps")
                if ist is not None:     # ledger-rolling wheels: integration step recorded directly (all substeps)
                    dz_int = sum(float(x["com_displacement_world_m"][2]) for x in ist if x.get("body_id") == b)
                    pe_src["ledger"] += 1
                else:                   # older wheels: symplectic Euler, dz = v_pos dt
                    dz_int = (e1[k][3][2] - J_rep[2] / st["M"][k]) * dt
                    pe_src["v_pos"] += 1
                pe_res = (e1[k][1] - e0[k][1]) - st["M"][k] * G * dz_int - pj[k]
                pe_cl[k] = abs(pe_res)
                pj_abs[k] = st["M"][k] * G * sum(abs(float(pc["com_translation_world_m"][2])) for pc in pcs)
                sys_n += 4; sys_abs += abs(e1[k][0]) + abs(e0[k][0]) + abs(e1[k][1]) + abs(e0[k][1])
            for s in live:
                a = acc[s]
                a["dE"] += dE; a["W_arm"] += W_arm; a["W_static"] += W_st; a["res"] += res
                a["st_n"] += st_n; a["st_abs"] += st_abs; a["sys_n"] += sys_n; a["sys_abs"] += sys_abs
                a["W_proj"] += pj; a["pj_n"] += 3; a["pj_abs"] += pj_abs; a["moving_partner"] |= mov
                a["pe_closure_max"] = max(a.get("pe_closure_max", 0.0), float(pe_cl.max()))
        if tick >= T_end:
            return "stop"
    _replay(fx, p2)
    # tolerances are floating-point summation bounds, not tuned: tol = n_terms * eps_f64 * sum|terms|
    rows, worst_sys, worst_st, worst_pj = [], -np.inf, (-np.inf, None, None, None), (-np.inf, None, None, None)
    u = lambda x: float(x) * 1e6
    for s in spans:
        a = acc[s]; excess = a["dE"] - a["W_arm"]; tol_sys = a["sys_n"] * EPS * a["sys_abs"]
        tol_st = a["st_n"] * EPS * a["st_abs"]; tol_pj = a["pj_n"] * EPS * a["pj_abs"]
        margin = a["W_static"] - tol_st                    # > 0 = static work above its own round-off bound
        # projection injection on a part with no moving partner (arm or moving body) in the window = finding
        pj_margin = np.where(a["moving_partner"], -np.inf, a["W_proj"] - tol_pj)
        j = int(margin.argmax()); jp = int(pj_margin.argmax())
        rows.append({"window_ticks": list(s), "dE_uJ": u(a["dE"]), "W_arm_uJ": u(a["W_arm"]),
                     "system_excess_uJ": u(excess), "system_tol_uJ": u(tol_sys),
                     "system_W_proj_uJ": u(a["W_proj"].sum()),
                     "pe_closure_max_per_tick_uJ": u(a.get("pe_closure_max", 0.0)),
                     "max_static_part": names[j], "static_work_uJ": u(a["W_static"][j]), "static_tol_uJ": u(tol_st[j]),
                     "static_part_closure_residual_uJ": u(abs(a["res"][j])),
                     "all_static_over_tol": [(names[k], u(a["W_static"][k]), u(tol_st[k]), u(a["W_proj"][k]))
                                             for k in np.nonzero(margin > 0)[0]],
                     "W_proj_positive_no_moving_partner": [(names[k], u(a["W_proj"][k]), u(tol_pj[k]))
                                                           for k in np.nonzero(pj_margin > 0)[0]],
                     "W_proj_top": [(names[k], u(a["W_proj"][k]), bool(a["moving_partner"][k]))
                                    for k in np.argsort(-a["W_proj"])[:5]]})
        worst_sys = max(worst_sys, excess - tol_sys)
        if margin[j] > worst_st[0]:
            worst_st = (float(margin[j]), names[j], list(s), (float(a["W_static"][j]), float(tol_st[j])))
        if pj_margin[jp] > worst_pj[0]:
            worst_pj = (float(pj_margin[jp]), names[jp], list(s), (float(a["W_proj"][jp]), float(tol_pj[jp])))
    ok = worst_sys <= 0 and worst_st[0] <= 0 and worst_pj[0] <= 0
    return ok, float(max(worst_sys, worst_st[0], worst_pj[0])), {
        "windows": rows, "worst_system_excess_minus_tol_uJ": u(worst_sys),
        "worst_static_margin_uJ": u(worst_st[0]), "worst_static_part": worst_st[1], "worst_static_window": worst_st[2],
        "worst_static_work_and_tol_uJ": [u(x) for x in worst_st[3]] if worst_st[3] else None,
        "worst_proj_margin_uJ": u(worst_pj[0]) if np.isfinite(worst_pj[0]) else None, "worst_proj_part": worst_pj[1],
        "worst_proj_window": worst_pj[2],
        "worst_proj_and_tol_uJ": [u(x) for x in worst_pj[3]] if worst_pj[3] else None,
        "pe_side_source_counts": pe_src}
