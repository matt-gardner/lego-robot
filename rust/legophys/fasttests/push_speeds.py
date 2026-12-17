"""Speeds of given bodies over a tick window in the ramped push_pile_v4_0001 replay (are energy-donating neighbours
moving?). usage (fasttests dir): push_speeds.py T0 T1 BODY [BODY ...]   (1-based body ids, as energy_balance.py)"""
import json, os, sys
import numpy as np
import legophys
T0, T1 = int(sys.argv[1]), int(sys.argv[2]); B = [int(b) for b in sys.argv[3:]]
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s_ramp.json"))); ramp = fx["ramp"]
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
for p in fx["parts"]:
    w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
tick, prev, out = 0, None, {b: [] for b in B}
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
        if T0 <= tick <= T1:
            V = np.asarray(w.velocities())
            for b in B:
                out[b].append(float(np.linalg.norm(V[b - 1, :3])))
        if tick > T1:
            break
    prev = g
    if tick > T1:
        break
for b in B:
    s = np.array(out[b]); print(json.dumps({"body": b, "speed_max_m_s": float(s.max()), "speed_mean_m_s": float(s.mean()),
                                            "speed_min_m_s": float(s.min())}))
