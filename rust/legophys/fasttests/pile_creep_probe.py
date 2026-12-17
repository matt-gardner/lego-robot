"""Creep diagnosis for one body of a generator pile, cold-built from pile.json (no snapshot restore => no cross-load).
usage: pile_creep_probe.py ATTEMPT_DIR SECONDS [ROW_TICKS comma list] [BODY_INDEX (python, default worst_path_index)]
Prints the body's speed every 0.1 s and, at each ROW_TICK (ticks after the cold start), every impulse-ledger row on the
body: partner, producer/phase, normal impulse, t/n vs pair mu, support slope (normal vs +z), the partner's material
velocity at the application point (is the support carried?), relative normal/tangent velocity after the step and the
row's work J.v_avg. Also a per-step energy balance of the body (KE, PE, sum of row work, residual)."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests")
import legophys
from lp_scene import Scene
d = sys.argv[1]; S = float(sys.argv[2])
ROW = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 and sys.argv[3] else []
pj = json.load(open(os.path.join(d, "pile.json")))
I = int(sys.argv[4]) if len(sys.argv) > 4 else pj["settlement"]["worst_path_index"]
B = I + 1                                   # engine body id
pieces = os.path.join(os.path.dirname(d), "pieces")
names = [p["part_id"] for p in pj["plan"]]
P0 = np.asarray(pj["final_poses_xyzwxyz"], float); V0 = np.asarray(pj["final_velocities"], float)
sc = Scene()
for nm, p in zip(names, P0):
    sc.add(json.load(open(os.path.join(pieces, nm + ".json"))), list(p[:3]), list(p[3:7]))
w = sc.build()
for sg in pj["static_geometry"]:
    assert sg["type"] == "box"
    w.add_static_box(list(sg["pos"]), list(sg["half_size"]), list(sg["quat"]), None)
w.set_velocities([list(v) for v in V0])
mp = {r["id"]: r for r in w.body_mass_properties()}
dt = w.dt
print(f"cold build: {len(names)} bodies, dt {dt}, body {B} = {mp[B]['name']} mass {mp[B]['mass_kg']*1e3:.3f} g mu {mp[B]['friction']}")
def R(q):
    a, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - a * z), 2 * (x * z + a * y)],
                     [2 * (x * y + a * z), 1 - 2 * (x * x + z * z), 2 * (y * z - a * x)],
                     [2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)]])
def snap():
    P, V = np.asarray(w.poses()), np.asarray(w.velocities())
    out = {}
    for i in range(1, len(P) + 1):
        c = P[i - 1][:3] + R(P[i - 1][3:7]) @ np.asarray(mp[i]["center_of_mass_m"], float)
        out[i] = (c, V[i - 1][:3].copy(), V[i - 1][3:].copy(), R(P[i - 1][3:7]))
    return out
def vpt(s, i, p):
    if not i:
        return np.zeros(3)
    c, v, o, _ = s[i]
    return v + np.cross(o, p - c)
def energy(s, i):
    c, v, o, Rm = s[i]
    Iw = Rm @ np.asarray(mp[i]["tensor_kg_m2"], float) @ Rm.T
    return 0.5 * mp[i]["mass_kg"] * v @ v, 0.5 * o @ Iw @ o, mp[i]["mass_kg"] * 9.81 * c[2]
n = int(round(S / dt)); X = []
ENERGY = os.environ.get("ENERGY") == "1"
EW = {}; Eseries = []; Wproj_sum = 0.0; Wint_sum = 0.0; resPE_sum = 0.0; resKE_sum = 0.0
if ENERGY:
    w.configure_impulse_ledger(True)
PROJ_TICKS = {int(x) for x in os.environ.get("PROJ_DIAG_TICKS", "").split(",") if x}
for k in range(1, n + 1):
    if ENERGY:
        e0 = snap()
        w.step(1)
        e1 = snap(); last = w.impulse_ledger(B)["last_native_interval"]
        c0_, v0_, o0_, _ = e0[B]; c1_, v1_, o1_, _ = e1[B]
        va_, oa_ = (v0_ + v1_) / 2, (o0_ + o1_) / 2
        mB = mp[B]["mass_kg"]; Jrep = np.zeros(3); Wrows = 0.0
        for r in last.get("pairs", []):
            mine = r["b"] if r["b"]["body_id"] == B else r["a"]; other = r["a"] if mine is r["b"] else r["b"]
            sg = 1.0 if mine is r["b"] else -1.0
            J = sg * np.asarray(r["impulse_on_b_world_ns"], float)
            M = np.asarray(r["moment_on_b_about_reference_world_nms"] if mine is r["b"] else r["moment_on_a_about_reference_world_nms"], float)
            if r.get("phase") == "velocity_repair":
                Jrep += J
            if not np.any(J) and not np.any(M):
                continue
            Jn = sg * np.asarray(r["normal_impulse_on_b_world_ns"], float); Jt = sg * np.asarray(r["tangent_impulse_on_b_world_ns"], float)
            lever = np.asarray(r["application_point_world_m"], float) - c1_
            Wn = Jn @ va_ + np.cross(lever, Jn) @ oa_; Wt = Jt @ va_ + np.cross(lever, Jt) @ oa_
            Wtot = J @ va_ + M @ oa_; Wrows += Wtot
            oid = other.get("body_id")
            pn = "table" if other["kind"] == "static" and oid == 0 else (f"static{oid}" if other["kind"] == "static" else (f"arm{other['link_id']}" if other["kind"] == "arm" else f"b{oid}:{mp[oid]['name'].split('#')[0]}"))
            key = (pn, f"{mine['subshape_id']}/{other.get('subshape_id')}", r["producer"], r["phase"])
            a = EW.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0.0, 0])   # normal, friction, couple(rest), total, positive-total, rows
            a[0] += Wn; a[1] += Wt; a[2] += Wtot - Wn - Wt; a[3] += Wtot; a[4] += max(Wtot, 0.0); a[5] += 1
        KT0, KR0, PE0 = energy(e0, B); KT1, KR1, PE1 = energy(e1, B)
        Wg = -mB * 9.81 * va_[2] * dt
        vpos = v1_ - Jrep / mB
        pcs = [pc for pc in last.get("pose_corrections", []) if pc["endpoint"].get("body_id") == B]
        Wp = sum(mB * 9.81 * float(pc["com_translation_world_m"][2]) for pc in pcs)
        steps = [s for s in last.get("integration_steps", []) if s["body_id"] == B]
        dz_int = float(steps[0]["com_displacement_world_m"][2]) if steps else vpos[2] * dt   # exact with substeps when recorded
        Wproj_sum += Wp; Wint_sum += mB * 9.81 * dz_int + Wg
        resPE_sum += (PE1 - PE0) - mB * 9.81 * dz_int - Wp
        resKE_sum += (KT1 + KR1 - KT0 - KR0) - Wrows - Wg
        Eseries.append((k, KT1, KR1, PE1))
        P = np.asarray(w.poses())[I]; V = np.asarray(w.velocities())[I]; X.append(P[:3].copy())
        if k % int(round(0.25 / dt)) == 0:
            print(f"t {k*dt:6.2f} KE {(KT1+KR1)*1e9:8.4f} nJ (rot {KR1*1e9:.4f}) PE-PE0 {(PE1-Eseries[0][3])*1e9:+9.4f} nJ |v| {np.linalg.norm(V[:3])*1e3:.3f} mm/s w {np.round(V[3:], 3).tolist()}")
        continue
    if PROJ_TICKS:
        if k in PROJ_TICKS:
            os.environ["LEGOPHYS_DIAG_PROJ_BODY"] = str(B); print(f"--- PROJ diag tick {k}", flush=True)
        else:
            os.environ.pop("LEGOPHYS_DIAG_PROJ_BODY", None)
    rec = k in ROW
    if rec:
        w.configure_impulse_ledger(True); s0 = snap()
    w.step(1)
    P = np.asarray(w.poses())[I]; V = np.asarray(w.velocities())[I]; X.append(P[:3].copy())
    if k % int(round(0.1 / dt)) == 0:
        print(f"t {k*dt:6.2f} s tick {k:5d} |v| {np.linalg.norm(V[:3])*1e3:7.3f} mm/s v {np.round(V[:3]*1e3, 3).tolist()} "
              f"w {np.round(V[3:], 4).tolist()} z {P[2]*1e3:.3f} mm")
    if rec:
        s1 = snap(); last = w.impulse_ledger(B)["last_native_interval"]
        KT0, KR0, PE0 = energy(s0, B); KT1, KR1, PE1 = energy(s1, B)
        va, oa = (s0[B][1] + s1[B][1]) / 2, (s0[B][2] + s1[B][2]) / 2
        print(f"\n== rows on body {B} ({mp[B]['name']}) over tick {k} (t {k*dt:.3f} s); v_com {np.round(s1[B][1]*1e3, 4).tolist()} mm/s")
        print(f"{'partner':>16} {'leaf':>5} {'producer/phase':<44} {'Jn_Ns':>10} {'t/n':>6} {'mu':>4} {'slope':>6} {'partner_v_mm/s':>24} {'vn_rel':>7} {'vt_rel':>7} {'gap_um':>7} {'W_nJ':>8}")
        Wsum = 0.0
        for r in last.get("pairs", []):
            mine = r["b"] if r["b"]["body_id"] == B else r["a"]; other = r["a"] if mine is r["b"] else r["b"]
            sgn = 1.0 if mine is r["b"] else -1.0
            J = sgn * np.asarray(r["impulse_on_b_world_ns"], float)
            key = "moment_on_b_about_reference_world_nms" if mine is r["b"] else "moment_on_a_about_reference_world_nms"
            M = np.asarray(r[key], float)
            if not np.any(J) and not np.any(M):
                continue
            nrm = sgn * np.asarray(r["normal_world"], float)
            p = np.asarray(r["application_point_world_m"], float)
            oid = other.get("body_id") if other["kind"] == "pile" else (0 if other["kind"] == "static" else None)
            Jn = float(J @ nrm); Jt = float(np.linalg.norm(J - Jn * nrm))
            pv = vpt(s1, oid, p) if oid else np.zeros(3)
            rel = vpt(s1, B, p) - pv; vn = float(rel @ nrm); vt = float(np.linalg.norm(rel - vn * nrm))
            Wr = float(J @ va + M @ oa); Wsum += Wr
            mu = max(mp[B]["friction"], 1.0 if oid == 0 else (mp[oid]["friction"] if oid else 0))
            slope = float(np.degrees(np.arccos(np.clip(abs(nrm[2]), 0, 1))))
            nm = "table" if other["kind"] == "static" and other.get("body_id") == 0 else (
                f"static{other.get('body_id')}" if other["kind"] == "static" else (f"arm{other['link_id']}" if other["kind"] == "arm" else f"b{oid}:{mp[oid]['name'].split('#')[0]}"))
            print(f"{nm:>16} {str(mine['subshape_id']) + '/' + str(other.get('subshape_id')):>7} {r['producer'] + '/' + r['phase']:<44} {Jn:>10.3e} {Jt/Jn if Jn > 0 else float('nan'):>6.3f} {mu:>4.2f} "
                  f"{slope:>6.2f} {str(np.round(pv*1e3, 3).tolist()):>24} {vn*1e3:>7.3f} {vt*1e3:>7.3f} {r['signed_gap_m']*1e6:>7.2f} {Wr*1e9:>8.4f}"
                  f"  n_into_me {np.round(nrm, 4).tolist()} pt_mm {np.round(p*1e3, 4).tolist()}")
        Wg = -mp[B]["mass_kg"] * 9.81 * va[2] * dt
        dKE = (KT1 + KR1) - (KT0 + KR0)
        dx = (s1[B][0] - s0[B][0]); vint = (s1[B][1]) * dt
        pcs = [pc for pc in last.get("pose_corrections", []) if pc["endpoint"].get("body_id") == B]
        print(f"   KE {KT1*1e9:.4f}+{KR1*1e9:.4f} nJ, dKE {dKE*1e9:+.5f} nJ, sum W_rows {Wsum*1e9:+.5f}, W_gravity {Wg*1e9:+.5f}, residual {(dKE-Wsum-Wg)*1e9:+.2e} nJ")
        print(f"   COM step dx {np.round(dx*1e6, 4).tolist()} um (|dx| {np.linalg.norm(dx)*1e6:.4f}); v_after*dt {np.round(vint*1e6, 4).tolist()} um")
        for pc in pcs:
            print(f"   pose correction {pc.get('producer')}: com_translation {np.round(np.asarray(pc.get('com_translation_world_m', [0,0,0]))*1e6, 4).tolist()} um,"
                  f" rotation_vector {np.round(np.asarray(pc.get('rotation_vector_world_rad') or [0,0,0]), 8).tolist()} rad")
        print()
        w.configure_impulse_ledger(False)
X = np.array(X)
if ENERGY:
    print(f"\nKE closure residual sum {resKE_sum*1e9:+.3e} nJ; PE: W_proj {Wproj_sum*1e9:+.4f} nJ, W_integrator {Wint_sum*1e9:+.4f} nJ, residual {resPE_sum*1e9:+.3e} nJ")
    print("cumulative work on body by (partner, my/their leaf, producer, phase), nJ: normal friction couple total | positive-only, rows")
    for key, a in sorted(EW.items(), key=lambda kv: -kv[1][4])[:24]:
        print(f"  {key[0]:>16} {key[1]:>7} {key[2] + '/' + key[3]:<50} {a[0]*1e9:+9.4f} {a[1]*1e9:+9.4f} {a[2]*1e9:+9.4f} {a[3]*1e9:+9.4f} | +{a[4]*1e9:8.4f} {a[5]:6d}")
for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (S - 1, S)]:
    i0, i1 = int(a / dt), min(int(b / dt), len(X)) - 1
    if i1 > i0:
        print(f"path {a:.0f}-{b:.0f} s: {np.linalg.norm(np.diff(X[i0:i1+1], axis=0), axis=1).sum()*1e3:.3f} mm, displacement {np.round((X[i1]-X[i0])*1e3, 3).tolist()} mm")
