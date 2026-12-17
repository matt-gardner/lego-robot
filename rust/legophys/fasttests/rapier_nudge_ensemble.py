"""Rapier-Coulomb nudge ensemble for a whole-pile mover (generalised s614_rapier_ensemble.py): body BODY (1-based)
nudged x += k*SCALE, k = 0..N-1; mover motion in the 2nd of 2 s, cold from poses + velocities.
FASTTESTS_GEOM_TOL respected (use 7.8e-8 for tube cases).
usage: python rapier_nudge_ensemble.py STATE BODY [n=20] [scale=4e-8]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oracles, oracle_geom
from lp_scene import Scene, DT
state, body = sys.argv[1], int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
scale = float(sys.argv[4]) if len(sys.argv) > 4 else 4e-8
# optional 5th arg "a:b" runs only k in [a, b) (parallel shards; merge the 'k' lines)
ks = range(*map(int, sys.argv[5].split(":"))) if len(sys.argv) > 5 else range(n)
st = json.load(open(os.path.join(HERE, "states", state)))
out = []
for k in ks:
    sc = Scene()
    for i, b in enumerate(st["bodies"]):
        p = list(b["pose_xyz_wxyz"])
        if i == body - 1:
            p[0] += k * scale
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    fr = oracles.rapier_run(sc, int(2.0 / DT), fixed=(), record_every=25, velocities=[b["vel"] for b in st["bodies"]],
                            extra={"friction_model": "coulomb"})
    X = np.array([f["bodies"][body - 1][:3] for f in fr]); h = len(X) // 2
    m = float(np.linalg.norm(X[h:] - X[h], axis=1).max() * 1e3)
    out.append(m); print(f"k {k} rapier {m:.4f} mm", flush=True)
print(json.dumps({"state": state, "body": body, "n": n, "scale": scale, "geom_tol": oracle_geom.TOL,
                  "median": float(np.median(out)), "p90": float(np.percentile(out, 90)), "values": out}))
