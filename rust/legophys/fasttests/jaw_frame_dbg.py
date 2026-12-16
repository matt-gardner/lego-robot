"""Debug: are the description link geoms expressed in the arm_poses() link frames? At the end of the close,
print brick-frame positions of the jaw pad geoms (gripper fixed_jaw_box4-like 'box' size .001 and moving jaw)."""
import json, os
import numpy as np
import legophys
from lp_scene import quat_rot

HERE = os.path.dirname(os.path.abspath(__file__))
fx = json.load(open(os.path.join(HERE, "fixtures", "grasp_3003_0p2_0p05.json")))
desc = json.loads(fx["compiled"]["description"])
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
p = fx["parts"][0]
tgt = w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
for g, t in fx["schedule"][:5]:
    w.control(g); w.step(t)
b = w.poses()[tgt - 1]
Rb = quat_rot(b[3:])
print("arm contacts (link, body, gap mm):", [(l, bb, round(d * 1e3, 3)) for l, bb, d in w.current_arm_contacts()][:8])
print("mapping keys:", list(w.mapping().keys()))
for li in (4, 5):
    f = w.arm_poses()[li]
    Rf = quat_rot(f[3:])
    for g in desc["links"][li]:
        if g["kind"] in ("box", "sphere") and min(g["size"][:1]) <= 0.00101:
            c = Rf @ np.asarray(g["pose"]["xyz"]) + np.asarray(f[:3])
            print(li, g["kind"], g["size"], "centre in brick frame mm", np.round(Rb.T @ (c - b[:3]) * 1e3, 2).tolist())
