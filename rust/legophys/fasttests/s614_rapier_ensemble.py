"""Rapier-Coulomb ensemble for c80b4_s614: 6565 (body 26) nudged x += k*4e-8 m, k=0..19; 2nd-second motion.
usage: python s614_rapier_ensemble.py [n=20] [scale=4e-8]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracles
from lp_scene import Scene, DT
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
scale = float(sys.argv[2]) if len(sys.argv) > 2 else 4e-8
st = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "states", "c80b4_end_seed_00614.json")))
out = []
for k in range(n):
    sc = Scene()
    for i, b in enumerate(st["bodies"]):
        p = list(b["pose_xyz_wxyz"])
        if i == 25:
            p[0] += k * scale
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    fr = oracles.rapier_run(sc, int(2.0 / DT), fixed=(), record_every=25, velocities=[b["vel"] for b in st["bodies"]],
                            extra={"friction_model": "coulomb"})
    X = np.array([f["bodies"][25][:3] for f in fr]); h = len(X) // 2
    m = float(np.linalg.norm(X[h:] - X[h], axis=1).max() * 1e3)
    out.append(m); print(f"k {k} rapier 6565 {m:.4f} mm", flush=True)
print(json.dumps({"n": n, "median": float(np.median(out)), "over_1p196": int(sum(x > 1.196 for x in out)), "values": out}))
