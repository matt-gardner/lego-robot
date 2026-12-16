"""Heavy-plate drop check: 3867p02 baseplate dropped nearly flat onto the table; final table depth after 3 s.
usage (fasttests dir): plate_drop.py"""
import json, sys
sys.path.insert(0, ".")
import numpy as np
from lp_scene import Scene
M = json.load(open("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0612-list26/batch_1110-1149/seed_01133/pieces/3867p02.json"))
def q(axis, deg):
    a = np.radians(deg) / 2; ax = np.asarray(axis, float) / np.linalg.norm(axis)
    return [float(np.cos(a)), *map(float, ax * np.sin(a))]
for k, (tilt, drop, vz) in enumerate([(1.4, 0.06, -2.0), (0.8, 0.06, -2.0), (2.0, 0.03, -2.5), (1.0, 0.08, -1.0), (0.3, 0.06, -2.0)]):
    sc = Scene()
    sc.add(M, [0.10, -0.17, drop], q([0.3, 1, 0], tilt))
    w = sc.build()
    w.set_velocities([[0, 0, vz, 0, 0, 0]])
    worst = 0.
    for t in range(1500):
        w.step(1)
        c = [x for x in w.current_contacts() if 0 in (x[0], x[1])]
        if c:
            worst = max(worst, -min(x[2] for x in c) * 1e3)
    c = [x for x in w.current_contacts() if 0 in (x[0], x[1])]
    end = -min(x[2] for x in c) * 1e3 if c else 0.
    print(f"case {k} tilt {tilt} drop {drop} vz {vz}: worst depth {worst:.4f} mm, end depth {end:.4f} mm")
