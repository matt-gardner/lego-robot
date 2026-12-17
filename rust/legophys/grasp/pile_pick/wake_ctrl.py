"""Control: wake the pile by nudging the target (no arm contact) and measure neighbour response.
mode compiled: arm world built like pp_record (rim in fixed, offset 0.22). mode snapshot: the production world.snapshot."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legophys
from pile_pick import build

mode, T = sys.argv[1], int(sys.argv[2])
P = os.environ["PILE"]
if mode == "compiled":
    w, *_ = build()
    w.control(list(w.joints()))
else:
    w = legophys.World.restore(open(P + "/world.snapshot", "rb").read())
sec = lambda s: int(round(s / w.dt))
w.step(sec(0.5))
P0 = np.asarray(w.poses())
mask = np.arange(len(P0)) != T
print(mode, "dt", w.dt, "speeds max before", float(np.max(w.speeds())) if hasattr(w, "speeds") else None)
if len(sys.argv) > 3 and sys.argv[3] == "nudge":
    v = np.asarray(w.velocities(), float)
    v[T][2] = -0.01                       # 10 mm/s downward on the target only (a light press)
    w.set_velocities(v.tolist())
for k, s in enumerate((0.1, 0.4, 1.0, 3.0)):
    w.step(sec(s if k == 0 else s - (0.1, 0.4, 1.0, 3.0)[k - 1]))
    d = np.linalg.norm(np.asarray(w.poses())[:, :3] - P0[:, :3], axis=1)[mask] * 1e3
    print(f"  t+{s}s neighbours: max {d.max():.3f} mm, n>0.1mm {int((d > .1).sum())}, n>1mm {int((d > 1).sum())}")
