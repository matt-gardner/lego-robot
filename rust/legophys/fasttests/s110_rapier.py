"""s110 tick-15000 warm-squeeze release: Rapier-Coulomb peak speed of 3070bph1 (#93) over 200 ticks.
Rapier start = poses + velocities read from the legophys snapshot (World.restore on the 0.6.12 venv); legophys
warm-start impulses / cached manifolds CANNOT be transferred (Rapier starts with zero accumulated impulses).
Also runs the legophys like-for-like arm (cold rebuild from the same poses + velocities) on this python's build.
n runs: run 0 exact, runs k>0 add N(0, 1e-5 m/s) to every linear velocity (rng seed k), as the kick ensemble.
usage: python s110_rapier.py [n=20]   -> JSON lines"""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legophys, oracles
from lp_scene import Scene
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SNAP = "/mnt/dockyard/lego-robot-data/outputs/pile-ejection-f4e-001/pre-onset-tick15000.snapshot"
PIECES = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v8-065/seed_00110/pieces"
w0 = legophys.World.restore(open(SNAP, "rb").read())
names = [p["name"].split("#")[0] for p in w0.body_mass_properties()]
P0, V0 = np.asarray(w0.poses(), float), np.asarray(w0.velocities(), float)
B = 92
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
sc = Scene()
for nm, p in zip(names, P0):
    sc.add(json.load(open(os.path.join(PIECES, nm + ".json"))), list(p[:3]), list(p[3:7]))
for k in range(n):
    V = V0.copy()
    if k:
        V[:, :3] += np.random.default_rng(k).normal(0, 1e-5, (len(V), 3))
    fr = oracles.rapier_run(sc, 200, fixed=(), record_every=1, velocities=V.tolist(), extra={"friction_model": "coulomb"})
    rv = max(float(np.linalg.norm(np.asarray(f["bodies"][B][7:10]))) for f in fr)
    w = sc.build(); w.set_velocities(V.tolist()); lv = 0.0
    for _ in range(200):
        w.step(1); lv = max(lv, float(np.linalg.norm(np.asarray(w.velocities())[B][:3])))
    print(json.dumps({"k": k, "rapier_peak_m_s": rv, "legophys_cold_peak_m_s": lv, "legophys_native": nat,
                      "v0_body93_m_s": float(np.linalg.norm(V0[B, :3]))}), flush=True)
