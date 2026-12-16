"""Rapier-Coulomb motion of a whole-pile mover (2nd second, cold from poses+velocities) at a given oracle
geometry tolerance (FASTTESTS_GEOM_TOL). usage: python oracle_seg_probe.py STATE BODY"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracles, oracle_geom
from lp_scene import Scene, DT
st = json.load(open(sys.argv[1])); i = int(sys.argv[2]) - 1
sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
fr = oracles.rapier_run(sc, int(2.0 / DT), fixed=(), record_every=25, velocities=[x.get("vel", [0.0] * 6) for x in st["bodies"]],
                        extra={"friction_model": "coulomb"})
X = np.array([[b[:3] for b in f["bodies"]] for f in fr]); h = len(X) // 2
mv = np.linalg.norm(X[h:] - X[h], axis=2).max(0) * 1e3
nseg = oracle_geom.segments_for(0.0024, 0.0016)[0]
print(json.dumps({"tol_m": oracle_geom.TOL, "nseg_r2.4/1.6": nseg, "mover": st["bodies"][i]["name"], "rapier_mm": round(float(mv[i]), 4),
                  "median_mm": round(float(np.median(mv)), 4)}))
