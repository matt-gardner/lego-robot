"""Lost-brick repro (arm_pick_primitive_after100 drop phase). usage (fasttests dir): lostbrick.py [BODY=63]"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
HERE = os.getcwd()
B = int(sys.argv[1]) if len(sys.argv) > 1 else 63
root = os.path.abspath(os.path.join(HERE, "..", "..", "..", "outputs", "solid_brick_v1", "after-100"))
w = legophys.World.primitive_3001()
step = 0
for ev in json.load(open(os.path.join(root, "drops.json")))["events"]:
    target = round(500 * ev["simulation_time_s"])
    w.step(target - step)
    step = target
    w.add_event(json.dumps(ev["placements"]))
print("events done at tick", step, flush=True)
hist = []
for k in range(1300):
    P = np.array(w.poses()); V = np.array(w.velocities()) if hasattr(w, "velocities") else None
    hist.append((step + k, P[B - 1].copy() if len(P) >= B else None, V[B - 1].copy() if V is not None and len(V) >= B else None))
    try:
        w.step(1)
    except Exception as e:
        print("FAIL at tick", step + k, repr(e)[:200])
        fast = [h for h in hist if h[2] is not None and np.linalg.norm(h[2][:3]) > 0.5]
        if fast:
            t0 = fast[0][0]
            for t, p, v in hist:
                if t0 - 4 <= t <= t0 + 2:
                    print("launch", t, np.round(p, 6).tolist(), np.round(v, 4).tolist())
        for t, p, v in hist[-8:]:
            print(t, None if p is None else np.round(p, 6).tolist(), None if v is None else np.round(v, 4).tolist())
        break
else:
    print("no failure")
