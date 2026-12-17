"""Replay push_pile_v4_0001_20mm_s_ramp.json exactly as the ramp scene does (run from fasttests dir).
Reports the link-4 jaw-tip speed during the sweep and the horizontal part-speed peak.
usage: ramp_probe.py [STRIDE]"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 5
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
ramp = fx["ramp"]
if os.environ.get("JITTER"):
    # basin test: every part start position += N(0, 1 um), fixed seed
    _rng = np.random.default_rng(int(os.environ["JITTER"]))
    for _p in fx["parts"]:
        _p["xyz"] = (np.asarray(_p["xyz"], float) + _rng.normal(0, 1e-6, 3)).tolist()
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
def quat_rot(q, v):
    q = np.asarray(q, float); u, s = q[1:], q[0]
    return 2 * np.dot(u, v) * u + (s * s - np.dot(u, u)) * v + 2 * s * np.cross(u, v)
def quat_inv_rot(q, v):
    q = np.asarray(q, float); return quat_rot(np.r_[q[0], -q[1:]], v)
# Jaw tip: the world point where link 4 struck body 18 at t 4.522 s in the step-goal run, fixed in the link-4
# frame using that run's link pose (o = (0.2334, 0.0727, 0.1034)); recomputed below from the pose at the first sweep tick.
P_WORLD_STEP = np.array([0.233618, 0.058946, -0.0001954])
local = None
tick, prev, vmax, peak = 0, None, 0.0, None
tip = []
for i, (g, ticks) in enumerate(fx["schedule"]):
    g = np.asarray(g, float)
    if i == 0:
        w.control(list(map(float, g))); w.step(ticks); tick += ticks; prev = g; continue
    ramped = i >= ramp["from_segment"]
    for k in range(1, ticks + 1):
        if ramped and k <= ramp["ticks"]:
            w.control(list(map(float, prev + (g - prev) * (k / ramp["ticks"]))))
        elif k == 1 or (ramped and k == ramp["ticks"] + 1):
            w.control(list(map(float, g)))
        w.step(1); tick += 1
        if i == ramp["from_segment"] and k == 1:
            pose = np.asarray(w.arm_poses())[4]
            # same link-frame offset as in the step run: offset there was P - o with o at that tick
            local = quat_inv_rot(pose[3:], P_WORLD_STEP - np.array([0.2334, 0.0727, 0.1034]))
        if ramped and i < len(fx["schedule"]) - 1 and tick % STRIDE == 0:
            pose = np.asarray(w.arm_poses())[4]; av = np.asarray(w.arm_velocities())[4]
            r = quat_rot(pose[3:], local)
            vt = av[:3] + np.cross(av[3:], r)
            tip.append((tick, float(np.linalg.norm(vt[:2])), float(np.linalg.norm(vt)), vt.tolist()))
        if k % 5 == 0 or k == ticks:
            v = np.asarray(w.velocities())[ids, :2]
            s = np.linalg.norm(v, axis=1)
            if s.max() > vmax:
                j = int(s.argmax())
                vmax = float(s.max())
                peak = {"tick": tick, "t": round(w.time, 4), "segment": i, "engine_body": ids[j] + 1,
                        "part": fx["parts"][j]["manifest"]["part_id"],
                        "v": np.round(np.asarray(w.velocities())[ids[j]], 4).tolist(),
                        "arm_contacts": [list(c) for c in w.current_arm_contacts()][:6]}
    prev = g
h = np.array([x[1] for x in tip]); f = np.array([x[2] for x in tip])
skip = [x for x in tip if x[0] >= tip[0][0] + 500]  # exclude the first segment's start-up from rest
hs = np.array([x[1] for x in skip])
print(f"jaw-tip horizontal speed over sweep (stride {STRIDE}, n={len(h)}): median {np.median(h)*1e3:.2f} mm/s, "
      f"p95 {np.percentile(h,95)*1e3:.2f}, max {h.max()*1e3:.2f} mm/s; 3D max {f.max()*1e3:.2f} mm/s")
print(f"  after the first segment: median {np.median(hs)*1e3:.2f}, max {hs.max()*1e3:.2f} mm/s")
mx = max(tip, key=lambda x: x[1]); print("  max at tick", mx[0], np.round(mx[3], 4).tolist())
print("peak horizontal part speed", round(vmax, 4), "m/s:", json.dumps(peak))
