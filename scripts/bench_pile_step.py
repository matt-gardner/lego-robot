"""Steady-state step cost of a settled catalog pile (what live RL would pay per tick).

Cold-resets a published pile (zero velocity),
warms up 0.5 s, then times N ticks. Native only.
"""
import json
import sys
import time
from pathlib import Path

import legophys

from so101.pile_state import cold_world

pile = Path(sys.argv[1])
w = cold_world(pile)
w.step(round(.5 / w.dt))
n = 500
t0 = time.perf_counter()
w.step(n)
dt = time.perf_counter() - t0
print(json.dumps({"engine": legophys.__version__, "pile": str(pile), "bodies": len(w.poses()), "dt_s": w.dt,
                  "ms_per_tick": dt / n * 1e3, "realtime_factor": (n * w.dt) / dt,
                  "contacts_now": len(w.current_contacts())}))
