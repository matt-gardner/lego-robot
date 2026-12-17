import json, os, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legophys
from pile_pick import build, quat_rot

mode = sys.argv[1]
P = os.environ["PILE"]
if mode == "compiled":
    w, *_ = build()
    w.control(list(w.joints()))
else:  # cold catalog rebuild (post_accept_gate.cold_world): pile.json poses, zero velocity, rim static boxes
    p = json.load(open(P + "/pile.json")); pieces = P + "/../pieces"
    w = None
    for row, ps in zip(p["plan"], p["final_poses_xyzwxyz"]):
        t = open(f"{pieces}/{row['part_id']}.json").read()
        if w is None:
            w = legophys.World.from_catalog_part(t, xyz=ps[:3], wxyz=ps[3:])
            for c, h in p["scene"]["rim"]["boxes"]:
                w.add_static_box(c, h, [1., 0., 0., 0.])
        else:
            w.add_catalog_part(t, ps[:3], ps[3:])
P0 = np.asarray(w.poses())
for s in (1, 2, 4, 8, 12):
    w.step(int(round((s - w.time) / w.dt)))
    Pn = np.asarray(w.poses())
    d = np.linalg.norm(Pn[:, :3] - P0[:, :3], axis=1) * 1e3
    R = quat_rot(P0[8][3:]).T @ quat_rot(Pn[8][3:])
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    print(f"{mode} dt {w.dt} t={s}s max disp {d.max():.3f} mm (body {d.argmax()}), body8 {d[8]:.3f} mm rot {ang:.3f} deg, n>0.5mm {int((d > .5).sum())}", flush=True)
