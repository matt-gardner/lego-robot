"""Link-4 velocity / schedule phase history for push_pile_v4_0001 (run from fasttests dir).
usage: arm_vel_history.py T0 T1 STRIDE [PX PY PZ world m point for contact-point velocity]"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
T0, T1, S = map(int, sys.argv[1:4])
P = np.array(list(map(float, sys.argv[4:7]))) if len(sys.argv) >= 7 else None
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s.json")))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
for p in fx["parts"]:
    w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
print("fixture keys:", sorted(k for k in fx.keys() if k not in ("compiled", "parts", "schedule")))
starts, t = [], 0
for i, (g, n) in enumerate(fx["schedule"]):
    starts.append((t, t + n, i)); t += n
def seg(tick):
    return next(((a, b, i) for a, b, i in starts if a <= tick < b), None)
tick = 0
for i, (g, n) in enumerate(fx["schedule"]):
    w.control(list(map(float, g)))
    left = n
    while left > 0 and tick < T1:
        if tick < T0:
            k = min(left, T0 - tick)
        else:
            k = min(left, S)
        w.step(k); tick += k; left -= k
        if tick >= T0:
            v = np.asarray(w.arm_velocities())[4]
            line = f"tick {tick} seg {seg(tick - 1)} ctrl {np.round(g, 4).tolist()} link4 v {np.round(v[:3], 4).tolist()} w {np.round(v[3:], 3).tolist()}"
            if P is not None:
                o = np.asarray(w.arm_poses())[4][:3]
                line += f" v@P {np.round(v[:3] + np.cross(v[3:], P - o), 4).tolist()} |o| {np.round(o, 4).tolist()}"
            print(line)
    if tick >= T1:
        break
