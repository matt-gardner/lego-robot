"""Smoke test for the oracle's kinematic bodies: two box jaws squeeze a 3003 and lift it 20 mm.
Expect: brick follows the jaws (slip ~0) with mu=1; with mu tiny the brick stays on the table."""
import json, sys
import numpy as np
import oracles
from lp_scene import Scene, box, TABLE_Z
from scenes import catalog, bounds_z

m = catalog("3003")
b = bounds_z(m)
hx = (b[1, 0] - b[0, 0]) / 2
z0 = TABLE_Z - b[0, 2]
cz = z0 + (b[0, 2] + b[1, 2]) / 2
for mu in (1.0, 1e-3):
    sc = Scene()
    sc.add(m, [0, 0, z0])
    jh = [0.003, 0.006, 0.004]
    for s in (1, -1):
        sc.add(box("jaw%d" % s, jh, friction=mu), [s * (hx + jh[0] + 0.001), 0, cz + 0.002])
    m0 = dict(json.loads(sc.items[0][0])); m0["material"]["friction"] = mu
    sc.items[0] = (json.dumps(m0),) + tuple(sc.items[0][1:])
    T = 1000
    paths = {1: [], 2: []}
    for k in range(T):
        close = min(k / 200, 1.0) * (0.001 + 5e-5)          # 50 um squeeze
        lift = 0.02 * min(max((k - 300) / 400, 0), 1)
        for i, s in ((1, 1), (2, -1)):
            paths[i].append([s * (hx + jh[0] + 0.001 - close), 0, cz + 0.002 + lift, 1, 0, 0, 0])
    fr = oracles.rapier_run(sc, T, fixed=(), record_every=100, kinematic=paths, extra={"friction_model": "coulomb"})
    z = [f["bodies"][0][2] - z0 for f in fr]
    jz = [f["bodies"][1][2] - (cz + 0.002) for f in fr]
    print("mu", mu, "brick dz mm", np.round(np.array(z) * 1e3, 3).tolist())
    print("      jaw dz mm", np.round(np.array(jz) * 1e3, 3).tolist())
