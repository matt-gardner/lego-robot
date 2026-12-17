"""Row trace for given bodies over the first ticks of a cold re-judge.
usage: row_trace.py STATE.json TICKS BODY[,BODY...]
Per tick: body displacement (um) and each solver row touching the bodies:
partner, leaf pair, gap um, world normal (toward body), |impulse| uNs, eligible."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lp_scene import Scene
from frozen import apply_static_boxes
from scipy.spatial.transform import Rotation as R

st = json.load(open(sys.argv[1])); T = int(sys.argv[2])
bodies = [int(x) for x in sys.argv[3].split(",")]
names = ["table"] + [b["name"] for b in st["bodies"]]
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build(); apply_static_boxes(w, st)
w.set_velocities([b["vel"] for b in st["bodies"]])
X0 = np.asarray(w.poses()).copy()


def rot(i):
    if i == 0:
        return np.eye(3)
    q = pre[i - 1, 3:]
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


for t in range(1, T + 1):
    pre = np.asarray(w.poses()).copy()
    w.step(1)
    P = np.asarray(w.poses())
    for bid in bodies:
        d = (P[bid - 1, :3] - X0[bid - 1, :3]) * 1e6
        rows = []
        for r in w.cached_pile_contact_geometry():
            a, c = r["pair"]
            if bid not in (a, c):
                continue
            other = c if a == bid else a
            nb = np.array(r["normal_body1"]) if a == bid else np.array(r["normal_body2"])
            n = rot(bid) @ nb  # outward normal of bid's own surface, world
            imp = np.linalg.norm(r["solver_impulse_world_ns"]) * 1e6
            rows.append((other, tuple(r["subshapes"]), round(r["signed_gap_m"] * 1e6, 1), np.round(-n, 2).tolist(), round(imp, 2), r["solver_eligible"]))
        print(f"t{t} body {bid} {names[bid]} disp um {np.round(d,1).tolist()} rows {len(rows)}")
        from collections import Counter
        print("   partners", dict(Counter(r[0] for r in rows)), "min gap per partner", {p: min(r[2] for r in rows if r[0] == p) for p in {r[0] for r in rows}}, "imp per partner", {p: round(sum(r[4] for r in rows if r[0] == p), 2) for p in {r[0] for r in rows}})
        for row in sorted(rows, key=lambda x: x[2])[:10]:
            print("   ", row[0], names[row[0]], *row[1:])
