"""Whole-pile Rapier-Coulomb reference from a portable state: per-body motion in the second half.
usage (fasttests dir): [FASTTESTS_GEOM_TOL=7.8e-8] python rapier_pile.py STATE.json BODY0 [seconds=2]"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import oracles
from frozen import load_state, add_static_boxes_to_oracle_scene
from lp_scene import Scene
st = load_state(sys.argv[1]); body = int(sys.argv[2]); secs = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
add_static_boxes_to_oracle_scene(sc, st)
n = len(st["bodies"])
steps = int(secs / 0.002)
fr = oracles.rapier_run(sc, steps, fixed=(), record_every=25, extra={"friction_model": "coulomb"})
X = np.array([[b[:3] for b in f["bodies"][:n]] for f in fr])
h = len(X) // 2
mv = np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3
top = np.argsort(-mv)[:3]
print(f"rapier body {body} 2nd-half max {mv[body]:.4f} mm; worst {[(int(i), round(float(mv[i]),4)) for i in top]}; total path {np.linalg.norm(X[-1,body]-X[0,body])*1e3:.4f} mm")
