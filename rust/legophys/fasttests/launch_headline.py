"""Launch classifier from a generation frame (A's gen_replay construction): rebuild frame F, run T s cold on legophys
and Rapier-Coulomb (pgs32/ale0.01), report peak horizontal speed of the given parts (1-based body ids).
usage: launch_headline.py ATTEMPT_DIR FRAME BODY[,BODY...] [seconds=0.4]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenes, oracles
from lp_scene import DT
att, f = sys.argv[1], int(sys.argv[2]); bodies = [int(x) for x in sys.argv[3].split(",")]
S = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
sc, vel, names = scenes._gen_frame_world(att, f)
n = int(S / DT)
w = sc.build(); w.set_velocities(vel)
lp = {b: 0.0 for b in bodies}
for _ in range(n):
    w.step(1); V = np.asarray(w.velocities())
    for b in bodies:
        lp[b] = max(lp[b], float(np.linalg.norm(V[b - 1, :2])))
fr = oracles.rapier_run(sc, n, fixed=(), record_every=1, velocities=vel,
                        extra={"friction_model": "coulomb", "pgs_iterations": 32, "allowed_linear_error": 0.01})
rp = {}
for b in bodies:
    X = np.array([x["bodies"][b - 1][:3] for x in fr], float)
    v = np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1) / DT
    rp[b] = float(v.max()) if len(v) else float("nan")
print(json.dumps({"attempt": att, "frame": f, "seconds": S, "oracle": "rapier-coulomb pgs32 ale0.01",
                  "parts": {str(b): {"name": names[b - 1], "legophys_peak_hspeed": round(lp[b], 3), "rapier_peak_hspeed": round(rp[b], 3)} for b in bodies}}))
