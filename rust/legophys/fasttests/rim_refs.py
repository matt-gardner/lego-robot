"""Rapier-Coulomb references for the v13 rim scenes (walls as fixed cuboids)."""
import json, math, glob, sys
import numpy as np
import scenes
from lp_scene import Scene, quat_axis, TABLE_Z

for n in ("rim_bar_30374_rolls_into_rim", "rim_tube_79306f1_rests_against_rim"):
    print(n, json.dumps(scenes.SCENES[n][0]()))

f = glob.glob("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/seed_00745/pieces/30374.json")[0]
r = 0.0016
sc = Scene(); sc.add(json.load(open(f)), [0.34, 0, TABLE_Z + r - 5e-6], quat_axis([1, 0, 0], -math.pi / 2))
R = scenes._rim_rapier(sc, 1500, velocities=[[0.3, 0, 0, 0, 0.3 / r, 0]], record_every=25)
x = R[:, 0, 0]
print("bar rapier: max past mm %.4f final x %.5f final z-rest mm %.4f v_end mm/s %.3f" % (
    (x.max() + r - scenes.RIM_INNER) * 1e3, x[-1], (R[-1, 0, 2] - TABLE_Z - r) * 1e3, np.linalg.norm(R[-1, 0, 7:10]) * 1e3))
print(" x trace", np.round(x[::6], 4).tolist())
f = glob.glob("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/seed_00740/pieces/79306-f1.json")[0]
sc = Scene(); sc.add(json.load(open(f)), [scenes.RIM_INNER - 0.002 - 5e-6, 0, TABLE_Z + 0.002 - 5e-6], quat_axis([0, 0, 1], math.pi / 2))
R = scenes._rim_rapier(sc, 1500, record_every=25)
P = R[2:, 0, :3]
print("tube rapier: drift mm %.4f pen mm %.4f" % (np.linalg.norm(P - P[0], axis=1).max() * 1e3,
      (R[:, 0, 0].max() + 0.002 - scenes.RIM_INNER) * 1e3))
