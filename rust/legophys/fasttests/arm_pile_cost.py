"""Arm + pile cost and fidelity harness for the arm-pile unification (run with PYTHONPATH=<wheel>:<perf-inputs dir>).
usage: arm_pile_cost.py [--dt 0.0005] [--sweep-s 4] OUT.json
World: perf's pile_pick.build() (robot-file SO-101 + accepted v13-rim pile batch_1430 seed_01445, 97 parts, rim boxes,
pile shifted +0.22 m in x). Phases (timed separately):
  park  : 2 s, arm holding its initial joints (pile at rest)
  sweep : closed gripper swept through the pile centre 8 mm above the table at 20 mm/s (IK waypoints every 5 mm,
          min-jerk phases via grasp/smooth_servo), contact-rich
Reports ms per native tick, ms per 1/30 s control step, real-time factor, and fidelity numbers: max part displacement
during park, the 2705 rod (body 8) travel/rotation during park, and max part speed during the sweep."""
import json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "grasp"))
import legophys
from pile_pick import build, quat_rot
from smooth_servo import SmoothServo

args = sys.argv[1:]
out = args[-1]
if "--dt" in args:
    os.environ["ARM_DT"] = args[args.index("--dt") + 1]
sweep_s = float(args[args.index("--sweep-s") + 1]) if "--sweep-s" in args else 4.0
w, robot, pile, texts, rim = build()
dt = w.dt
n = len(w.poses())
res = dict(version=getattr(legophys, "__version__", "?"), dt=dt, parts=n, env={k: v for k, v in os.environ.items() if k.startswith("LEGOPHYS_")})
P0 = np.asarray(w.poses())
q0 = np.asarray(w.joints())
w.control(list(map(float, q0)))
park = int(round(2.0 / dt))
t0 = time.perf_counter(); c0 = time.process_time()
w.step(park)
tp = time.perf_counter() - t0; cp = time.process_time() - c0
P1 = np.asarray(w.poses())
d = np.linalg.norm(P1[:, :3] - P0[:, :3], axis=1) * 1e3
Rr = quat_rot(P0[8][3:]).T @ quat_rot(P1[8][3:])
res["park"] = dict(ticks=park, wall_s=tp, cpu_s=cp, cpu_ms_per_tick=cp / park * 1e3, cpu_rtf=2.0 / cp, ms_per_tick=tp / park * 1e3, ms_per_control_step_30hz=tp / park * 1e3 * (1 / 30) / dt,
                   rtf=2.0 / tp, max_disp_mm=float(d.max()), max_disp_body=int(d.argmax()), n_over_0p5mm=int((d > 0.5).sum()),
                   rod8_travel_mm=float(d[8]), rod8_rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))))
print("park", json.dumps(res["park"]), flush=True)
# sweep: closed gripper through the pile centre, 8 mm above the table. Starts 15 mm OUTSIDE the pile footprint:
# approach (joint space) to a hover point 40 mm above the start, descend vertically at 20 mm/s, then sweep at
# 20 mm/s. (Earlier versions started at 60% of the half-extent, i.e. inside the pile, so the untimed 1.5 s
# approach plunged the closed gripper into the pile and the sweep began among flying parts.)
_mp0 = w.body_mass_properties()
dyn = np.array([m["mass_kg"] > 0 for m in _mp0])
P = np.asarray(w.poses())[:, :3]
c = P[dyn].mean(0)
radial = math.atan2(c[1], c[0]); perp = np.array([-math.sin(radial), math.cos(radial), 0.])
half = float(np.abs((P[dyn] - c) @ perp).max()) + 0.015
start, end = c + perp * half, c - perp * half
start[2] = end[2] = -0.003 + 0.008 + 0.0024
hover = start + np.array([0., 0., 0.040])
closed = w.arm_limits()[5][0]
seed = np.r_[q0[:5], closed]

def ik_line(a, b, seed):
    out, xs = [], []
    m = max(1, int(np.linalg.norm(b - a) / 0.005))
    for k in range(m + 1):
        x = a + (b - a) * k / m
        q, ep, er, ok = robot.ik(w, "grasp", x.tolist(), radial + math.pi / 2, seed=list(seed))
        seed = np.r_[q[:5], closed]; out.append(seed.copy()); xs.append(x)
    return out, xs
descend, xd = ik_line(hover, start, seed)
path, xp = ik_line(start, end, descend[-1])
res["sweep_geometry"] = dict(centre=c.tolist(), half_m=half, start=start.tolist(), end=end.tolist(), hover=hover.tolist())
servo = SmoothServo(w, q0=list(map(float, q0)))
vmax = [0.0]
servo.on_tick = lambda: None
pre = {"approach_max_speed": 0.0, "descend_max_speed": 0.0}
def _pre(key):
    def f():
        pre[key] = max(pre[key], float(np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1).max()))
    return f
servo.on_tick = _pre("approach_max_speed")
servo.move(descend[0], int(round(1.5 / dt)))       # approach to the hover point (not timed)
seg_ticks = int(round(0.005 / 0.02 / dt))
servo.on_tick = _pre("descend_max_speed")
SPEED, ACCEL = 0.020, 0.1                          # m/s, m/s^2 at the grasp point (SmoothServo limits: cruise + ramps)
servo.path(descend[1:], max_speed=SPEED, max_accel=ACCEL, points=xd)   # vertical descent (not timed)
n_pre = len(servo.cmd_log)
res["pre_sweep"] = pre
print("pre", json.dumps(pre), flush=True)
t0 = time.perf_counter(); c0 = time.process_time()
ticks = 0
def watch():
    Vall = np.asarray(w.velocities())
    V = np.linalg.norm(Vall[:, :3], axis=1)
    j = int(V.argmax()); v = float(V[j])
    if v > vmax[0]:
        vmax[0] = v; vwho[:] = [j, round(float(w.time), 4)]
    # energy bound (push_pile ramp_energy_bound's law): KE <= 1/2 m (0.1 m/s)^2 + m g (zCOM_max - zCOM)
    P = np.asarray(w.poses())
    zc = np.array([P[i, 2] + (np.asarray(quat_rot(P[i, 3:7])) @ CL[i])[2] for i in range(n)])
    np.maximum(zmax, zc, out=zmax)
    ke = np.empty(n)
    for i in range(n):
        R = np.asarray(quat_rot(P[i, 3:7])); om = Vall[i, 3:]
        ke[i] = 0.5 * MS[i] * Vall[i, :3] @ Vall[i, :3] + 0.5 * om @ (R @ IB[i] @ R.T) @ om
    den = 0.5 * MS * 0.1 ** 2 + MS * 9.81 * np.maximum(0.0, zmax - zc)
    ratio = np.where(den > 0, ke / np.where(den > 0, den, 1.0), 0.0)
    jr = int(ratio.argmax())
    if ratio[jr] > ebound[0]:
        ebound[:] = [float(ratio[jr]), jr, round(float(w.time), 4), float(ke[jr] * 1e6), float((zmax[jr] - zc[jr]) * 1e3), float(V[jr])]
    spd_trace.append((round(float(w.time), 4), v, j, float(ratio[jr]), jr))
    if EWIN and EWIN[0] - dt <= w.time <= EWIN[1]:
        if ewe[0] is None:
            from work_energy_window import WorkEnergy
            ewe[0] = WorkEnergy(w); ewe[0].pre(w)
        else:
            ewe[0].post(w)
    if PROBE and PROBE[1] - dt <= w.time <= PROBE[2]:
        pb = PROBE[0]
        if not probe_on[0]:
            w.configure_impulse_ledger(True); probe_on[0] = True
            return
        led = w.impulse_ledger(pb + 1)["last_native_interval"] or {}   # poses index i = body id i + 1
        agg = {}
        for r in led.get("pairs", []):
            on_b = r["b"].get("body_id") == pb + 1
            o = r["a"] if on_b else r["b"]
            key = "%s:%s|%s|%s" % (o.get("kind"), o.get("body_id") if o.get("kind") != "arm" else o.get("link_id"), r.get("producer"), r.get("phase"))
            J = (1.0 if on_b else -1.0) * np.asarray(r["impulse_on_b_world_ns"], float)
            Mo = np.asarray(r["moment_on_b_about_reference_world_nms"] if on_b else r["moment_on_a_about_reference_world_nms"], float)
            a = agg.setdefault(key, {"J": np.zeros(3), "M": np.zeros(3), "n": 0, "gap_min_um": 1e9, "spec": 0})
            a["J"] += J; a["M"] += Mo; a["n"] += 1; a["gap_min_um"] = min(a["gap_min_um"], r["signed_gap_m"] * 1e6)
            a["spec"] += int(bool(r.get("speculative")))
        probe_log.append({"t": round(float(w.time), 5), "v": Vall[pb, :3].tolist(), "w": Vall[pb, 3:].tolist(), "z_mm": float(zc[pb] * 1e3),
                          "ratio": float(ratio[pb]),
                          "partners": {k2: {"J": a["J"].tolist(), "M": a["M"].tolist(), "n": a["n"], "gap_min_um": a["gap_min_um"], "spec": a["spec"]}
                                       for k2, a in sorted(agg.items(), key=lambda kv: -np.linalg.norm(kv[1]["J"]))[:8]},
                          "pose_corrections": led.get("pose_corrections", []), "missing": led.get("missing_producers", [])})
PROBE = [int(x) if i == 0 else float(x) for i, x in enumerate(os.environ["PROBE"].split(","))] if os.environ.get("PROBE") else None
EWIN = [float(x) for x in os.environ["ENERGY"].split(",")] if os.environ.get("ENERGY") else None
ewe = [None]
probe_on = [False]; probe_log = []
vwho = [None, None]; spd_trace = []; ebound = [0.0, None, None, None, None, None]
_mp = w.body_mass_properties()
MS = np.array([m["mass_kg"] for m in _mp]); CL = np.array([m["center_of_mass_m"] for m in _mp])
IB = [np.asarray(m["tensor_kg_m2"]).reshape(3, 3) for m in _mp]
assert len(MS) == n, (len(MS), n)
_P = np.asarray(w.poses())
zmax = np.array([_P[i, 2] + (np.asarray(quat_rot(_P[i, 3:7])) @ CL[i])[2] for i in range(n)])
servo.on_tick = watch
# 20 mm/s cruise with min-jerk ramps (SmoothServo max_speed/max_accel along the Cartesian waypoints); the path is
# truncated to what fits in sweep_s.
nseg = max(1, min(len(path) - 1, int(round(sweep_s * SPEED / 0.005))))
res["sweep_geometry"]["swept_m"] = nseg * 0.005
res["sweep_geometry"]["max_speed_mps"] = SPEED; res["sweep_geometry"]["max_accel_mps2"] = ACCEL
servo.path(path[1:nseg + 1], max_speed=SPEED, max_accel=ACCEL, points=xp[:nseg + 1])
res["sweep_geometry"]["profile"] = servo.last_profile
ticks = len(servo.cmd_log) - n_pre
ts = time.perf_counter() - t0; cs = time.process_time() - c0
res["sweep"] = dict(ticks=ticks, sim_s=ticks * dt, wall_s=ts, cpu_s=cs, cpu_ms_per_tick=cs / ticks * 1e3, cpu_rtf=ticks * dt / cs, ms_per_tick=ts / ticks * 1e3,
                    ms_per_control_step_30hz=ts / ticks * 1e3 * (1 / 30) / dt, rtf=ticks * dt / ts, max_part_speed_mps=vmax[0],
                    max_speed_body=vwho[0], max_speed_t=vwho[1],
                    energy_bound_max_ratio=ebound[0], energy_bound_body=ebound[1], energy_bound_t=ebound[2],
                    energy_bound_ke_uJ=ebound[3], energy_bound_com_drop_mm=ebound[4], energy_bound_speed=ebound[5],
                    n_ticks_over_0p1=sum(1 for x in spd_trace if x[1] > 0.1), n_ticks_over_0p3=sum(1 for x in spd_trace if x[1] > 0.3),
                    n_ticks_energy_ratio_over_1=sum(1 for x in spd_trace if x[3] > 1.0))
res["sweep_speed_trace"] = spd_trace
if PROBE:
    res["probe"] = {"body": PROBE[0], "window": PROBE[1:], "log": probe_log}
if ewe[0] is not None:
    res["work_energy"] = ewe[0].report()
    res["work_energy"]["window"] = EWIN
    res["work_energy_per_tick"] = ewe[0].per_tick
    res["work_energy_parts_of_interest"] = {str(b): {"static_uJ": float(ewe[0].W_static[b] * 1e6), "W_proj_uJ": float(ewe[0].W_proj[b] * 1e6),
                                                     "closure_max_uJ": float(ewe[0].res_max[b] * 1e6)} for b in (29, 40, 51, 77, 109) if b < len(ewe[0].M)}
    print("work_energy", json.dumps(res["work_energy"]), flush=True)
names = getattr(w, "body_names", None)
try:
    res["body_names"] = list(w.body_names()) if callable(names) else None
except Exception:
    res["body_names"] = None
print("sweep", json.dumps(res["sweep"]), flush=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
