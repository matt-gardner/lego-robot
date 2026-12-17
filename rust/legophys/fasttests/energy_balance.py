"""Per-tick energy balance of one body through the ramped push_pile_v4_0001 replay (run from fasttests dir).
usage: energy_balance.py T0 T1 BODY [OUT.json]
Per tick: KE_trans, KE_rot, PE (COM height), and per-row work from the impulse ledger:
  W_row = J_on_B . v_com_avg + M_on_B(about COM) . w_avg,   v_avg = (v_before + v_after)/2
which sums exactly to dKE for simultaneous impulses at constant inertia. Gravity work on KE: -m g v_avg.z dt.
PE side matches the symplectic-Euler update (dz = v_pos dt, v_pos = v_after minus post-integration velocity_repair impulses / m):
W_proj = m g * (pose-correction COM translation).z from the ledger only; W_integrator = m g (v_pos - v_avg).z dt is the
integration term (not a projection); residual_PE = dPE - m g v_pos.z dt - W_proj should be ~0."""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
T0, T1, B = map(int, sys.argv[1:4])
OUT = sys.argv[4] if len(sys.argv) > 4 else None
G = 9.81
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
ramp = fx["ramp"]
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
SNAP = os.environ.get("SNAP")   # path of a squeeze_replay export from THIS wheel (native checked); starts at its tick
SNAP_T = 0
if SNAP:
    import hashlib
    meta = json.load(open(SNAP + ".json"))
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
    assert meta["native"] == nat, f"snapshot from native {meta['native']}, this wheel is {nat}: no cross-load"
    w = legophys.World.restore(open(SNAP, "rb").read())
    SNAP_T = int(meta["tick"])
    assert SNAP_T <= T0, "SNAP tick must be <= T0"
mp = next(r for r in w.body_mass_properties() if r["id"] == B)
m = float(mp["mass_kg"]); c_local = np.asarray(mp["center_of_mass_m"], float)
I_key = "tensor_kg_m2"
I_body = np.asarray(mp[I_key], float).reshape(3, 3)
print("body", B, mp["name"], "mass_kg", m, "com_local_m", c_local.tolist(), I_key, np.round(I_body, 12).tolist())
dt = None
def R(q):
    w_, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                     [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                     [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])
def state():
    p = np.asarray(w.poses())[B - 1]; v = np.asarray(w.velocities())[B - 1]
    Rm = R(p[3:7]); com = p[:3] + Rm @ c_local
    return p, Rm, com, v[:3].copy(), v[3:].copy()
def energy(Rm, com, v, om):
    Iw = Rm @ I_body @ Rm.T
    return 0.5 * m * v @ v, 0.5 * om @ Iw @ om, m * G * com[2]
def partner(r):
    o = r["a"] if r["b"]["body_id"] == B else r["b"]
    return "arm%d" % o["link_id"] if o["kind"] == "arm" else ("table" if o["kind"] == "static" else "b%d" % o["body_id"])
rows_out, prev_state = [], None
tick, prev = 0, None
checked = False
for i, (g, ticks) in enumerate(fx["schedule"]):
    g = np.asarray(g, float)
    if i == 0:
        if SNAP_T >= ticks:
            tick += ticks; prev = g; dt = w.dt; last_goal = g; continue
        assert not SNAP, "SNAP inside the settle segment is not supported"
        w.control(list(map(float, g))); w.step(ticks); tick += ticks; prev = g; dt = w.dt; continue
    ramped = i >= ramp["from_segment"]
    for k in range(1, ticks + 1):
        if ramped and k <= ramp["ticks"]:
            last_goal = prev + (g - prev) * (k / ramp["ticks"])
        elif k == 1 or (ramped and k == ramp["ticks"] + 1):
            last_goal = g
        if tick + 1 <= SNAP_T:
            tick += 1; continue
        if SNAP and tick == SNAP_T:
            w.control(list(map(float, last_goal)))      # restored world: re-command the current goal
        if ramped and k <= ramp["ticks"]:
            w.control(list(map(float, prev + (g - prev) * (k / ramp["ticks"]))))
        elif k == 1 or (ramped and k == ramp["ticks"] + 1):
            w.control(list(map(float, g)))
        live = T0 < tick + 1 <= T1
        if live:
            if prev_state is None:
                w.configure_impulse_ledger(True)
            s0 = state()
        w.step(1); tick += 1
        if live:
            s1 = state()
            p0, R0, c0, v0, o0 = s0; p1, R1, c1, v1, o1 = s1
            if not checked:
                # which point does velocities() describe, and in which frame is spin?
                d_com = (c1 - c0) / dt; d_org = (p1[:3] - p0[:3]) / dt
                dR = R1 @ R0.T
                ang = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * dt)
                print("velocity check: v_after", np.round(v1, 5).tolist(), "dCOM/dt", np.round(d_com, 5).tolist(),
                      "dOrigin/dt", np.round(d_org, 5).tolist())
                print("spin check: w_after", np.round(o1, 4).tolist(), "world dR/dt", np.round(ang, 4).tolist(),
                      "body-frame", np.round(R1.T @ ang, 4).tolist())
                checked = True
            KT0, KR0, PE0 = energy(R0, c0, v0, o0); KT1, KR1, PE1 = energy(R1, c1, v1, o1)
            va, oa = (v0 + v1) / 2, (o0 + o1) / 2
            last = w.impulse_ledger(B)["last_native_interval"]
            groups = {}
            for r in last.get("pairs", []):
                sgn = 1.0 if r["b"]["body_id"] == B else -1.0
                J = sgn * np.asarray(r["impulse_on_b_world_ns"], float)
                if not np.any(J) and not np.any(r.get("pure_couple_on_b_world_nms") or [0]):
                    continue
                Jn = sgn * np.asarray(r["normal_impulse_on_b_world_ns"], float)
                Jt = sgn * np.asarray(r["tangent_impulse_on_b_world_ns"], float)
                key = "moment_on_b_about_reference_world_nms" if r["b"]["body_id"] == B else "moment_on_a_about_reference_world_nms"
                M = np.asarray(r[key], float)
                C = sgn * np.asarray(r.get("pure_couple_on_b_world_nms") or [0, 0, 0], float)
                # split the moment: lever part of normal / tangent, and the pure couple
                lever = np.asarray(r["application_point_world_m"], float) - c1
                Wn = Jn @ va + np.cross(lever, Jn) @ oa
                Wt = Jt @ va + np.cross(lever, Jt) @ oa
                Wc = C @ oa
                Wtot = J @ va + M @ oa
                gap = float(r.get("signed_gap_m") or 0.0)
                cls = "spec" if r.get("speculative") else ("band+" if gap > 0 else ("pen" if gap < 0 else "gap0"))
                gk = (partner(r), r["phase"] + "/" + cls)
                a = groups.setdefault(gk, {"normal": 0.0, "friction": 0.0, "couple": 0.0, "total": 0.0, "rows": 0,
                                           "max_gap_um": -1e9, "min_gap_um": 1e9})
                a["max_gap_um"] = max(a["max_gap_um"], gap * 1e6); a["min_gap_um"] = min(a["min_gap_um"], gap * 1e6)
                a["normal"] += Wn; a["friction"] += Wt; a["couple"] += Wc; a["total"] += Wtot; a["rows"] += 1
            pc = [x for x in last.get("pose_corrections", []) if x["endpoint"].get("body_id") == B]
            # Post-integration velocity repairs change v after positions were integrated: the position update used
            # v_after - J_repair / m.
            J_rep = np.zeros(3)
            for r in last.get("pairs", []):
                if r.get("phase") == "velocity_repair" and B in (r["a"].get("body_id"), r["b"].get("body_id")):
                    J_rep += (1.0 if r["b"]["body_id"] == B else -1.0) * np.asarray(r["impulse_on_b_world_ns"], float)
            v_pos = v1 - J_rep / m
            Wg = -m * G * va[2] * dt                       # gravity work on KE (impulse-exact, v_avg)
            steps = [s for s in last.get("integration_steps", []) if s["body_id"] == B]
            # PE change of the position update: the recorded integration step when the ledger has it (exact with
            # substeps), else the symplectic-Euler estimate dz = v_pos dt
            dPE_int = m * G * (float(steps[0]["com_displacement_world_m"][2]) if steps else v_pos[2] * dt)
            W_proj = sum(m * G * float(x["com_translation_world_m"][2]) for x in pc)   # PE change by pose corrections only
            Wsum = sum(a["total"] for a in groups.values())
            dE = (KT1 + KR1 + PE1) - (KT0 + KR0 + PE0)
            dKE = (KT1 + KR1) - (KT0 + KR0)
            row = {"tick": tick, "t": round(w.time, 4), "KE_trans": KT1, "KE_rot": KR1, "PE": PE1, "E": KT1 + KR1 + PE1,
                   "dE": dE, "dKE": dKE, "W_rows": Wsum, "W_gravity": Wg,
                   "W_proj": W_proj, "W_integrator": dPE_int + Wg,          # m g (v+ - v_avg).z dt: integration term, not a projection
                   "residual_PE": (PE1 - PE0) - dPE_int - W_proj,
                   "residual_KE": dKE - Wsum - Wg, "speed": float(np.linalg.norm(v1)),
                   "com_z_mm": c1[2] * 1e3,
                   "groups": {f"{p}|{ph}": a for (p, ph), a in groups.items()},
                   "pose_corrections": pc,
                   "partner_speed": {f"b{j}": float(np.linalg.norm(np.asarray(w.velocities())[j - 1][:3]))
                                     for j in {int(k[0][1:]) for k in groups if k[0].startswith("b")}}}
            rows_out.append(row)
            prev_state = s1
        if tick >= T1:
            break
    prev = g
    if tick >= T1:
        break
E = np.array([r["E"] for r in rows_out])
print(f"\nticks {rows_out[0]['tick']}..{rows_out[-1]['tick']}: E start {E[0]*1e6:.3f} uJ, end {E[-1]*1e6:.3f} uJ, "
      f"max {E.max()*1e6:.3f} at tick {rows_out[int(E.argmax())]['tick']}")
print(f"{'tick':>6} {'t':>7} {'|v|':>7} {'comz_mm':>8} {'KEt_uJ':>8} {'KEr_uJ':>8} {'PE_uJ':>9} {'E_uJ':>9} {'dE_nJ':>8} "
      f"{'Wrows_nJ':>9} {'Wg_nJ':>8} {'resKE_nJ':>9} {'Wproj_nJ':>9} {'Wint_nJ':>8} {'resPE_nJ':>9}  largest group works (nJ)")
for r in rows_out:
    gs = sorted(r["groups"].items(), key=lambda kv: -abs(kv[1]["total"]))[:4]
    gtxt = "  ".join(f"{k}: n{v['normal']*1e9:+.1f} f{v['friction']*1e9:+.1f} c{v['couple']*1e9:+.1f}"
                     + (f" [v{r['partner_speed'].get(k.split('|')[0], 0)*1e3:.0f}mm/s]" if k.startswith("b") else "") for k, v in gs)
    print(f"{r['tick']:>6} {r['t']:>7.4f} {r['speed']:>7.4f} {r['com_z_mm']:>8.3f} {r['KE_trans']*1e6:>8.3f} {r['KE_rot']*1e6:>8.3f} "
          f"{r['PE']*1e6:>9.3f} {r['E']*1e6:>9.3f} {r['dE']*1e9:>8.2f} {r['W_rows']*1e9:>9.2f} {r['W_gravity']*1e9:>8.2f} "
          f"{r['residual_KE']*1e9:>9.2f} {r['W_proj']*1e9:>9.3f} {r['W_integrator']*1e9:>8.3f} {r['residual_PE']*1e9:>9.2e}  {gtxt}")
tot = {}
for r in rows_out:
    for k, v in r["groups"].items():
        a = tot.setdefault(k, {"normal": 0.0, "friction": 0.0, "couple": 0.0, "total": 0.0})
        for f in a:
            a[f] += v[f]
print("\ncumulative work by partner|phase (uJ):")
for k, v in sorted(tot.items(), key=lambda kv: -abs(kv[1]["total"])):
    print(f"  {k:<40} total {v['total']*1e6:+.4f}  normal {v['normal']*1e6:+.4f}  friction {v['friction']*1e6:+.4f}  couple {v['couple']*1e6:+.4f}")
print("sum residual_KE (uJ)", sum(r["residual_KE"] for r in rows_out) * 1e6,
      " sum W_proj (pose corrections, uJ)", sum(r["W_proj"] for r in rows_out) * 1e6,
      " sum W_integrator (uJ)", sum(r["W_integrator"] for r in rows_out) * 1e6,
      " sum residual_PE (uJ)", sum(r["residual_PE"] for r in rows_out) * 1e6)
if OUT:
    json.dump({"body": B, "mass_kg": m, "rows": rows_out, "cumulative": tot}, open(OUT, "w"))
    print("wrote", OUT)
