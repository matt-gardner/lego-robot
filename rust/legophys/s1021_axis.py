"""s1021: angle between body 27's angular velocity and the line through its two support witnesses; COM height
above that line; per-tick, cold rebuild (wheel on PYTHONPATH, FT env = fasttests dir)."""
import json, os, sys
sys.path.insert(0, os.environ["FT"])
import numpy as np
from lp_scene import Scene
dd, i, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = json.load(open(os.path.join(dd, "pile.json")))
sc = Scene()
for pl, p in zip(d["plan"], d["final_poses_xyzwxyz"]):
    sc.add(json.load(open(os.path.join(dd, "..", "pieces", pl["part_id"] + ".json"))), p[:3], p[3:])
w = sc.build()


def qrot(q):
    a, b, c, e = q
    return np.array([[1-2*(c*c+e*e), 2*(b*c-a*e), 2*(b*e+a*c)], [2*(b*c+a*e), 1-2*(b*b+e*e), 2*(c*e-a*b)], [2*(b*e-a*c), 2*(c*e+a*b), 1-2*(b*b+c*c)]])


for k in range(T):
    w.step(1)
    if k % 10:
        continue
    P = np.array(w.poses()); V = np.array(w.velocities())
    rows = [r for r in w.cached_pile_contact_geometry() if i + 1 in r["pair"] and r["solver_eligible"] and r["signed_gap_m"] < 0]
    pts = []
    for r in rows:
        a = r["pair"][0] - 1
        pb = np.array(r["point_body1_m"])
        pts.append(P[a, :3] + qrot(P[a, 3:]) @ pb if a >= 0 else pb)
    om = V[i, 3:]
    com = P[i, :3]
    s = ""
    if len(pts) >= 2:
        pts = np.array(pts); far = max(((x, y) for x in range(len(pts)) for y in range(len(pts))), key=lambda t: np.linalg.norm(pts[t[0]] - pts[t[1]]))
        L = pts[far[1]] - pts[far[0]]; span = np.linalg.norm(L); L /= span
        ang = np.degrees(np.arccos(min(1, abs(om @ L) / (np.linalg.norm(om) + 1e-12))))
        rel = com - pts[far[0]]; perp = rel - L * (rel @ L)
        s = f"span_mm {span*1e3:.2f} omega_vs_line_deg {ang:5.1f} com_off_line_mm {np.round(perp*1e3,3).tolist()}"
    print(f"t{k} rows {len(rows)} |w| {np.linalg.norm(om):.3f} z {com[2]*1e3:.4f} {s}")
