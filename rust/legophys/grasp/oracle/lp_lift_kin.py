"""Replay a grasp_capture fixture in legophys (from_compiled + schedule) and report, around the first lift
segment, gripper (link 4) and brick heights per tick, plus per-jaw loads. Compare with mj_lift_kin.py."""
import json, os, sys
import numpy as np
import legophys
fx = json.load(open(sys.argv[1]))
close = os.environ.get("CLOSE")
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
w.step(fx.get("pre_ticks", 0)) if fx.get("pre_ticks") else None
p = fx["parts"][0]
added = False
out = []
for i, (g, ticks) in enumerate(fx["schedule"]):
    if not added and w.tick >= p["at_tick"]:
        tgt = w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1; added = True
    g = list(g)
    if close is not None and i >= 3:
        g[5] = float(close)
    w.control(g)
    for k in range(ticks):
        w.step(1)
        if i == 5 and k < 60:
            out.append((k + 1, w.arm_poses()[4][2] * 1e3, w.poses()[tgt][2] * 1e3, list(np.round(w.jaw_loads(tgt + 1), 3))))
    if i == 4:
        z_settle = (w.arm_poses()[4][2] * 1e3, w.poses()[tgt][2] * 1e3, list(np.round(w.jaw_loads(tgt + 1), 3)))
print("dt", w.dt, "settle gripper/brick z mm, loads", z_settle)
for r in out[::3]:
    print(r)
