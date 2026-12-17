"""Tick-by-tick arm state around the push-ramp joint jump.  usage: push_jump_probe.py FT T0 T1"""
import json, os, sys
import numpy as np
ft, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
import legophys
fx = json.load(open(os.path.join(ft, "fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
for p in fx["parts"]:
    w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
print("dt", w.dt)
done = False
for i, (g, ticks) in enumerate(fx["schedule"]):
    w.control(list(map(float, g)))
    for k in range(ticks):
        if w.time + w.dt < t0:
            w.step(1); continue
        w.step(1)
        ac = w.arm_contacts()
        cur = w.current_arm_contacts()
        print(f"t {w.time:.4f} seg {i} q {np.round(w.joints(), 3).tolist()} dq {np.round(w.joint_velocities(), 2).tolist()} "
              f"depth_mm {w.arm_depth()*1e3:.3f} arm_contacts {len(ac)} cur {[(int(c[0]), int(c[1])) for c in cur][:6]}")
        if w.time >= t1:
            done = True; break
    if done:
        break
