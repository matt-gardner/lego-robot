"""Debug transport reach on a pile: reach_probe.py (env as dense_run; TARGET, HEADING_DEG, LIFT_Z)."""
import math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pile_pick as _pp
import dense_tilt
import json
d = Path(os.environ["PILE"]); pj = json.loads((d / "pile.json").read_text())
P = np.asarray(pj["final_poses_xyzwxyz"], float)
dense_tilt._place_P(P, math.radians(float(os.environ.get("PILE_YAW_DEG", "0"))), np.array([float(os.environ["OFFX"]), float(os.environ["OFFY"])]))
w, robot, pile, texts, rim = _pp.build()
q0 = np.asarray(w.joints(), float)
x, y = [float(v) for v in os.environ["SITE"].split(",")]
z = float(os.environ.get("LIFT_Z", "0.0564"))
h0 = math.radians(float(os.environ["HEADING_DEG"]))
for corot in (0, 1):
    for ang in range(-110, 111, 10):
        for r in (0.16, 0.20, 0.24, 0.28):
            pass
    rows = []
    for ang in range(-110, 111, 15):
        for r in (0.14, 0.18, 0.22, 0.26, 0.30):
            a = math.radians(ang)
            p = [r * math.cos(a), r * math.sin(a), z]
            h = h0 + (a - math.atan2(y, x)) * corot
            q, ep, er, ok = robot.ik(w, "grasp", p, h, seed=list(map(float, q0)))
            rows.append("#" if ok else ".")
        rows.append(f" {ang}\n")
    print("corotate", corot, "rows=azimuth, cols r .14 .18 .22 .26 .30")
    print("".join(rows))
