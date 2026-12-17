"""Peak arm joint speeds (finite differences per tick) while replaying a stack fixture member (stack_press_ens jitter).
The 488e89b case: with arm-only post-solve projection, the grasp squeeze injected ~1 rad/s of pan yaw (stack_press m13).
usage (fasttests dir): stack_joint_speed.py FIXTURE MEMBER [SIGMA=1e-6]"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys

fx = json.load(open(os.path.join("fixtures", sys.argv[1]))); k = int(sys.argv[2]); SIG = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6
if k:
    rng = np.random.default_rng(k)
    for p in fx["parts"]: p["xyz"] = (np.asarray(p["xyz"], float) + rng.normal(0, SIG, 3)).tolist()
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
for p in fx["parts"]:
    w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
q_prev = np.asarray(w.joints(), float); dt = w.dt
peak = np.zeros(6); seg_peak = []; tick = 0; pan_series = {}
for si, (goal, n) in enumerate(fx["schedule"]):
    w.control(list(map(float, goal)))
    sp = np.zeros(6); pans = []
    for _ in range(int(n)):
        w.step(1); tick += 1
        q = np.asarray(w.joints(), float); v = np.abs(q - q_prev) / dt; q_prev = q
        sp = np.maximum(sp, v); pans.append(q[0])
    pan_series[si] = np.asarray(pans)
    peak = np.maximum(peak, sp); seg_peak.append((si, int(n), float(goal[5]), sp.round(3).tolist()))
    if si == 3:
        print(f"close segment: pan range {np.ptp(pan_series[3])*1e3:.4f} mrad, finite-diff pan peak {sp[0]:.4f} rad/s, "
              f"gripper end {q[5]:.4f}", flush=True)
        if os.environ.get("PAN_OUT"):
            np.save(os.environ["PAN_OUT"], np.r_[pan_series[2][-1:], pan_series[3]])
        if os.environ.get("STOP_AFTER_CLOSE"):
            sys.exit(0)
print("dt", dt, "ticks", tick, "CONFIG", legophys.CONFIG)
print("peak |dq| per joint (rad/s) [pan, lift, elbow, wrist_flex, wrist_roll, gripper]:", peak.round(3).tolist())
worst = sorted(seg_peak, key=lambda s: -s[3][0])[:5]
print("segments with the largest pan speed (segment, ticks, gripper goal, per-joint peak):")
for s in worst: print("  ", s)
print("grasp segments 2..8 (descend, close, settle, lift, hold ...):")
for s in seg_peak[2:9]: print("  ", s)
