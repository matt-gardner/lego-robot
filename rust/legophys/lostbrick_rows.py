"""Contacts of BODY around the launch tick in the primitive after-100 drop. usage (fasttests dir): lostbrick_rows.py BODY TICK"""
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
for t in (T, T + 1):
    print("== tick", t, "v", np.round(np.array(w.velocities())[B - 1], 3).tolist())
    for c in w.cached_pile_contact_geometry() if t == T else []:
        s = json.dumps(c) if not isinstance(c, str) else c
        if f"{B}" in s[:40]:
            print("cached", s[:300])
    for c in w.current_contacts_with_methods():
        if B in tuple(c[:2]) or (B - 1) in tuple(c[:2]):
            print("cur", str(c)[:300])
    sys.stderr.write(f"TICKMARK {t}\n"); sys.stderr.flush()
    w.step(1)
