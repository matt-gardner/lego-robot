import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GOAL", "0.12,0.0")
import cmd_record as C
from pile_pick import build, quat_rot
w, robot, pile, texts, rim = build()
q0 = np.asarray(w.joints(), float)
ctr = np.array([float(v) for v in os.environ["CTR"].split(",")])
stats = {"ik": 0, "behind": 0, "n": 0}
rows = []
bd = ctr[:2] / np.linalg.norm(ctr[:2])
for dz in (0.06, 0.09, 0.12, 0.15):
    for back in (-0.06, -0.03, 0.0, 0.03, 0.06, 0.09):
        for side in (-0.03, 0, 0.03):
            site = np.r_[ctr[:2] - bd * back + np.array([-bd[1], bd[0]]) * side, ctr[2] + dz]
            for hd in np.linspace(-math.pi, math.pi, 12, endpoint=False):
                stats["n"] += 1
                q, ep, er, ok = robot.ik(w, "grasp", list(map(float, site)), float(hd), seed=list(map(float, q0)))
                if not ok:
                    continue
                stats["ik"] += 1
                cp = robot.site_pose(w, "wrist_cam", list(map(float, np.r_[q[:5], C.CLOSE])))
                u, v, dep = C.project(cp, ctr)
                if u is None:
                    stats["behind"] += 1; continue
                rows.append((max(abs(u - .5), abs(v - .5)), float(np.linalg.norm(np.asarray(cp[:3]) - ctr)), dz, back, side, round(math.degrees(hd)), u, v))
print(stats)
rows.sort()
for r in rows[:15]:
    print(np.round(r, 3))
