"""Cold whole-pile rebuild of a portable state: per-body motion in the 2nd second, with and without the
recorded velocities.  usage (fasttests dir): python cold_pile.py STATE.json BODY0 [seconds=2]"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from frozen import load_state, apply_static_boxes
from lp_scene import Scene
st = load_state(sys.argv[1]); body = int(sys.argv[2]); secs = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
for vel in (False, True):
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    apply_static_boxes(w, st)
    if vel:
        w.set_velocities([b["vel"] for b in st["bodies"]])
    n = int(secs / w.dt / 25)
    X = []
    for _ in range(n):
        w.step(25)
        X.append(np.asarray(w.poses())[:, :3])
    X = np.array(X)
    h = n // 2
    mv = np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3
    top = np.argsort(-mv)[:3]
    print(f"{'warmvel' if vel else 'cold   '} body {body} 2nd-half max {mv[body]:.4f} mm; worst {[(int(i), round(float(mv[i]),4)) for i in top]}")
