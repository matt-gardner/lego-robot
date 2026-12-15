"""Steady-state step cost of a settled catalog pile (what live RL would pay per tick).

Loads a pile's final poses from pile.json into a fresh native world (zero velocity),
warms up 0.5 s, then times N ticks. Native only.
"""
import json
import sys
import time
from pathlib import Path

import legophys

pile = Path(sys.argv[1])
p = json.loads((pile / "pile.json").read_text())
pieces = pile.parent / "pieces"
w = None
for r, q in zip(p["plan"], p["final_poses_xyzwxyz"]):
    t = (pieces / f"{r['part_id']}.json").read_text()
    if w is None:
        w = legophys.World.from_catalog_part(t, xyz=q[:3], wxyz=q[3:])
    else:
        w.add_catalog_part(t, q[:3], q[3:])
w.step(round(.5 / w.dt))
n = 500
t0 = time.perf_counter()
w.step(n)
dt = time.perf_counter() - t0
print(json.dumps({"engine": legophys.__version__, "pile": str(pile), "bodies": len(p["plan"]), "dt_s": w.dt,
                  "ms_per_tick": dt / n * 1e3, "realtime_factor": (n * w.dt) / dt,
                  "contacts_now": len(w.current_contacts())}))
