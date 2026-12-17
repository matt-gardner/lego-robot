"""Where does the roll-off energy go? B's cyl_on_cyl scene (solid bar rolling over a fixed bar) with the impulse ledger.
usage (fasttests dir): roll_energy.py [r_mm=1.6] [R_mm=1.6] [th0_deg=5] [stop_deg=40]
Timing-free: per tick the bar's total energy E = KE + PE vs its release value (exact rolling conserves E), and the
ledger work split: normal / friction / rolling-resistance couple / pose corrections / integration term
(m g (dz_integrated - v_avg.z dt)), with the KE and PE residuals. Kinematics per tick: contact slip speed (tangential
velocity of the bar's material point at the contact row), rolling ratio omega*r / ((R+r) th_dot), angle between each
row normal and the exact line of centres. Crossing times at 15/25/35 deg are linearly interpolated (no +-1 tick error)
and compared with the exact integral, as is th_dot from the bar's COM velocity (not a finite difference)."""
import sys, math, json
sys.path.insert(0, ".")
import numpy as np
from lp_scene import Scene, DT
from frozen import env_manifest
import scenes
r = float(sys.argv[1]) * 1e-3 if len(sys.argv) > 1 else 0.0016
R = float(sys.argv[2]) * 1e-3 if len(sys.argv) > 2 else 0.0016
th0 = math.radians(float(sys.argv[3]) if len(sys.argv) > 3 else 5.0)
STOP = math.radians(float(sys.argv[4]) if len(sys.argv) > 4 else 40.0)
G = 9.81
hl = 0.012
q = list(scenes.quat_axis([1, 0, 0], math.pi / 2))
mass = scenes.ABS_DENSITY_ * math.pi * r * r * 2 * hl
ia, it = 0.5 * mass * r * r, mass * (3 * r * r + (2 * hl) ** 2) / 12
bar = {"schema": "rust-catalog-part-v1", "schema_version": 1, "part_id": "bar",
       "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
       "frame": {"up": "+Z", "handedness": "right", "metres_per_ldu": 0.0004, "ldraw_to_body": [[1, 0, 0], [0, 0, 1], [0, -1, 0]]},
       "inertial": {"mass_kg": mass, "center_of_mass_m": [0, 0, 0], "principal_axes_wxyz": [1.0, 0, 0, 0],
                    "diagonal_kg_m2": [it, it, ia], "model": "analytic"},
       "material": {"density_kg_m3": scenes.ABS_DENSITY_, "friction": 0.5, "measured": False},
       "shapes": [{"kind": "cylinder", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]}, "radius_m": r, "half_length_m": hl}],
       "provenance": {"fasttests": "bar"}}
c0 = np.array([0.0, 0.0, scenes.FLOOR + 0.006])
fixed = {"kind": "cylinder", "pose": {"xyz": list(c0), "quat": q}, "radius_m": R, "half_length_m": hl}
sc = Scene()
sc.add(env_manifest([fixed]), [0, 0, 0])
top = c0 + (R + r) * np.array([math.sin(th0), 0, math.cos(th0)])
sc.add(bar, list(top), q)
w = sc.build()
w.configure_impulse_ledger(True)
mp = {x["id"]: x for x in w.body_mass_properties()}
B = max(mp)                     # the bar: last added body
m = float(mp[B]["mass_kg"]); I_body = np.asarray(mp[B]["tensor_kg_m2"], float).reshape(3, 3)
cl = np.asarray(mp[B]["center_of_mass_m"], float)
print(f"bodies {sorted(mp)} bar id {B} mass {m*1e6:.3f} mg (analytic {mass*1e6:.3f}); dt {w.dt}; r {r*1e3} R {R*1e3} th0 {math.degrees(th0):.1f} deg")
def Rq(qq):
    w_, x, y, z = qq
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                     [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                     [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])
def state():
    p = np.asarray(w.poses())[B - 1]; v = np.asarray(w.velocities())[B - 1]
    Rm = Rq(p[3:7]); com = p[:3] + Rm @ cl
    return Rm, com, v[:3].copy(), v[3:].copy()
def energy(Rm, com, v, om):
    return 0.5 * m * v @ v + 0.5 * om @ (Rm @ I_body @ Rm.T) @ om, m * G * com[2]
Rm, com, v, om = state(); K, U = energy(Rm, com, v, om); E0 = K + U
tot = {k: 0.0 for k in ("normal", "friction", "rolling", "proj", "integrator", "resKE", "resPE", "gravity")}
rows_out, ths, ts = [], [th0], [0.0]
tick = 0
while True:
    s0 = state(); w.step(1); tick += 1; s1 = state()
    (R0, c0_, v0, o0), (R1, c1, v1, o1) = s0, s1
    K0, U0 = energy(*s0); K1, U1 = energy(*s1)
    va, oa = (v0 + v1) / 2, (o0 + o1) / 2
    L = w.impulse_ledger()["last_native_interval"]
    Wn = Wt = Wr = 0.0; slip, nang, jn_sum, jt_sum = [], [], 0.0, 0.0
    rel = c1 - c0; line0 = (c0_ - c0) / np.linalg.norm(c0_ - c0)   # line of centres at tick start (rows are built there)
    for rr in L.get("pairs", []):
        a, b = rr["a"].get("body_id") or 0, rr["b"].get("body_id") or 0
        if B not in (a, b):
            continue
        sg = 1.0 if b == B else -1.0
        if rr["producer"] == "pile_rolling_resistance":
            C = sg * np.asarray(rr.get("pure_couple_on_b_world_nms") or [0, 0, 0], float)
            Wr += C @ oa
            continue
        Jn = sg * np.asarray(rr["normal_impulse_on_b_world_ns"], float); Jt = sg * np.asarray(rr["tangent_impulse_on_b_world_ns"], float)
        pt = np.asarray(rr["application_point_world_m"], float); lev = pt - c0_
        M = np.asarray(rr["moment_on_b_about_reference_world_nms" if b == B else "moment_on_a_about_reference_world_nms"], float)
        Wtot_row = (Jn + Jt) @ va + M @ oa
        Wn_row = Jn @ va + np.cross(lev, Jn) @ oa
        Wn += Wn_row; Wt += Wtot_row - Wn_row
        n = sg * np.asarray(rr["normal_world"], float)
        if np.linalg.norm(Jn) > 0:
            vc = v1 + np.cross(o1, pt - c1); vt = vc - (vc @ n) * n
            slip.append(np.linalg.norm(vt)); jn_sum += np.linalg.norm(Jn); jt_sum += np.linalg.norm(Jt)
            nang.append(math.degrees(math.acos(min(1.0, abs(n @ line0)))))
    pc = sum(m * G * float(x["com_translation_world_m"][2]) for x in L.get("pose_corrections", []) if x["endpoint"].get("body_id") == B)
    stp = [s for s in L.get("integration_steps", []) if s["body_id"] == B]
    dz = float(stp[0]["com_displacement_world_m"][2]) if stp else v1[2] * w.dt
    Wg = -m * G * va[2] * w.dt
    resKE = (K1 - K0) - (Wn + Wt + Wr) - Wg
    Wint = m * G * dz + Wg
    resPE = (U1 - U0) - m * G * dz - pc
    for k, val in (("normal", Wn), ("friction", Wt), ("rolling", Wr), ("proj", pc), ("integrator", Wint), ("resKE", resKE), ("resPE", resPE), ("gravity", Wg)):
        tot[k] += val
    th = math.atan2(rel[0], rel[2])
    thdot = (v1 @ np.array([math.cos(th), 0, -math.sin(th)])) / np.linalg.norm(rel)   # tangential COM speed / |c - c0|
    roll = (abs(o1[1]) * r) / ((R + r) * thdot) if thdot > 1e-9 else float("nan")
    ths.append(th); ts.append(tick * w.dt)
    rows_out.append(dict(tick=tick, th=math.degrees(th), dE=(K1 + U1 - E0), Wn=tot["normal"], Wt=tot["friction"], Wr=tot["rolling"],
                         proj=tot["proj"], Wint=tot["integrator"], resKE=tot["resKE"], resPE=tot["resPE"], slip=max(slip, default=0.0),
                         nang=max(nang, default=float("nan")), tn=(jt_sum / jn_sum if jn_sum else float("nan")), roll=roll,
                         thdot=thdot, dist=np.linalg.norm(rel) - (R + r)))
    if th > STOP or tick > 2000:
        break
print(f"{'tick':>5} {'th_deg':>7} {'dE_nJ':>9} {'Wn_nJ':>8} {'Wt_nJ':>8} {'Wroll_nJ':>8} {'Wproj':>7} {'Wint':>7} {'resKE':>8} {'resPE':>8} "
      f"{'slip_mm/s':>9} {'n_vs_line':>9} {'t/n':>6} {'roll':>6} {'gap_um':>7}")
step = max(1, len(rows_out) // 30)
for x in rows_out[::step] + [rows_out[-1]]:
    print(f"{x['tick']:>5} {x['th']:>7.2f} {x['dE']*1e9:>9.3f} {x['Wn']*1e9:>8.3f} {x['Wt']*1e9:>8.3f} {x['Wr']*1e9:>8.3f} {x['proj']*1e9:>7.3f} "
          f"{x['Wint']*1e9:>7.3f} {x['resKE']*1e9:>8.3f} {x['resPE']*1e9:>8.3f} {x['slip']*1e3:>9.3f} {x['nang']:>9.3f} {x['tn']:>6.3f} {x['roll']:>6.3f} {x['dist']*1e6:>7.2f}")
ths, ts = np.array(ths), np.array(ts)
def t_exact(tgt):
    xs = np.linspace(th0, tgt, 200001)[1:]
    return np.trapezoid(1 / np.sqrt(4 / 3 * G * (math.cos(th0) - np.cos(xs)) / (R + r)), xs)
print(f"E0 {E0*1e9:.3f} nJ (KE+PE above origin); exact KE at th: 3/4 m (R+r)^2 th_dot^2 = m g (R+r)(cos th0 - cos th)")
for d in (15, 25, 35):
    tg = math.radians(d)
    if ths.max() < tg:
        print(f"  {d} deg: not reached"); continue
    i = int(np.argmax(ths >= tg)); t_int = ts[i - 1] + (tg - ths[i - 1]) / (ths[i] - ths[i - 1]) * (ts[i] - ts[i - 1])
    te = t_exact(tg)
    x = rows_out[i - 1]
    wx = math.sqrt(4 / 3 * G * (math.cos(th0) - math.cos(math.radians(x["th"]))) / (R + r))
    KEx = m * G * (R + r) * (math.cos(th0) - math.cos(math.radians(x["th"])))
    print(f"  {d} deg: t interp {t_int:.5f} s exact {te:.5f} ({(t_int-te)/te*100:+.2f}%); at tick {x['tick']} (th {x['th']:.2f}) th_dot(COM) {x['thdot']:.3f} "
          f"exact {wx:.3f} ({(x['thdot']-wx)/wx*100:+.2f}%); energy lost {-x['dE']*1e9:.3f} nJ = {-x['dE']/KEx*100:.2f}% of exact KE")
print("cumulative (nJ):", "  ".join(f"{k} {v*1e9:+.3f}" for k, v in tot.items()))
