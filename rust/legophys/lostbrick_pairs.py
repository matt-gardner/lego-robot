"""Cached rows of python body IDX at TICK in the primitive after-100 drop. usage: lostbrick_pairs.py IDX TICK"""
import json, os, sys
import numpy as np
import legophys
B, T = int(sys.argv[1]), int(sys.argv[2])
root = os.path.abspath(os.path.join(os.getcwd(), "..", "..", "..", "outputs", "solid_brick_v1", "after-100"))
w = legophys.World.primitive_3001()
step = 0
for ev in json.load(open(os.path.join(root, "drops.json")))["events"]:
    target = round(500 * ev["simulation_time_s"])
    w.step(target - step)
    step = target
    w.add_event(json.dumps(ev["placements"]))
w.step(T - step)
print("n poses", len(w.poses()), "v", np.round(np.array(w.velocities())[B], 3).tolist())
for c in w.cached_pile_contact_geometry():
    c = json.loads(c) if isinstance(c, str) else c
    if B in c["pair"] or (B + 1) in c["pair"]:
        print(c["pair"], c["subshapes"], "n1", np.round(c["normal_body1"], 3).tolist(),
              {k: (round(v * 1e3, 4) if isinstance(v, float) else v) for k, v in c.items() if k not in ("pair", "subshapes", "normal_body1", "normal_body2", "point_body1_m", "point_body2_m")})
