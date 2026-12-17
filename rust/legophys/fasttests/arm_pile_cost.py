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
# sweep: closed gripper through the pile centre, 8 mm above the table
P = np.asarray(w.poses())[:, :3]
c = P.mean(0)
half = float(np.abs(P[:, :2] - c[:2]).max()) * 0.6
radial = math.atan2(c[1], c[0]); perp = np.array([-math.sin(radial), math.cos(radial), 0.])
start, end = c + perp * half, c - perp * half
start[2] = end[2] = -0.003 + 0.008 + 0.0024
closed = w.arm_limits()[5][0]
seed = np.r_[q0[:5], closed]
path = []
m = int(np.linalg.norm(end - start) / 0.005)
for k in range(m + 1):
    q, ep, er, ok = robot.ik(w, "grasp", (start + (end - start) * k / m).tolist(), radial + math.pi / 2, seed=list(seed))
    seed = np.r_[q[:5], closed]; path.append(seed.copy())
above = path[0].copy()
servo = SmoothServo(w, q0=list(map(float, q0)))
vmax = [0.0]
servo.on_tick = lambda: None
servo.move(above, int(round(1.5 / dt)))            # approach (not timed)
seg_ticks = int(round(0.005 / 0.02 / dt))
t0 = time.perf_counter(); c0 = time.process_time()
ticks = 0
def watch():
    v = np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1).max()
    vmax[0] = max(vmax[0], float(v))
servo.on_tick = watch
budget = int(round(sweep_s / dt))
servo.path(path[1:], min(budget, seg_ticks * (len(path) - 1)))
ticks = len(servo.cmd_log) - int(round(1.5 / dt))
ts = time.perf_counter() - t0; cs = time.process_time() - c0
res["sweep"] = dict(ticks=ticks, sim_s=ticks * dt, wall_s=ts, cpu_s=cs, cpu_ms_per_tick=cs / ticks * 1e3, cpu_rtf=ticks * dt / cs, ms_per_tick=ts / ticks * 1e3,
                    ms_per_control_step_30hz=ts / ticks * 1e3 * (1 / 30) / dt, rtf=ticks * dt / ts, max_part_speed_mps=vmax[0])
print("sweep", json.dumps(res["sweep"]), flush=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
