"""Round-trip check for static boxes in portable states: build a world with a part + the v13 rim, snapshot,
restore, record static_boxes(), rebuild cold with apply_static_boxes, compare statics and a 200-tick trajectory;
also check the Rapier oracle scene gets the walls as fixed bodies."""
import json, sys
import numpy as np
import legophys
import scenes
from frozen import state_static_boxes, apply_static_boxes, add_static_boxes_to_oracle_scene
from lp_scene import Scene, quat_axis, TABLE_Z
import oracles, glob, math

f = glob.glob("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/seed_00745/pieces/30374.json")[0]
man = json.load(open(f))
sc = Scene()
sc.add(man, [0.385, 0.0, TABLE_Z + 0.0016 - 5e-6], quat_axis([1, 0, 0], -math.pi / 2))
w, _ = scenes._rim_world(sc)
w.set_velocities([[0.1, 0, 0, 0, 0.1 / 0.0016, 0]])
w.step(10)
snap = w.save()
w2 = legophys.World.restore(snap)
st = {"bodies": [{"pose_xyz_wxyz": list(p), "vel": list(v)} for p, v in zip(w2.poses(), w2.velocities())],
      "static_boxes": state_static_boxes(w2)}
print("statics recorded:", len(st["static_boxes"]), st["static_boxes"][0])
sc2 = Scene()
p = st["bodies"][0]["pose_xyz_wxyz"]
sc2.add(man, p[:3], p[3:])
w3 = sc2.build()
assert apply_static_boxes(w3, st) is None
assert [tuple(np.round(b[1], 12)) for b in w3.static_boxes()] == [tuple(np.round(b["center_m"], 12)) for b in st["static_boxes"]]
w3.set_velocities([st["bodies"][0]["vel"]])
w2.step(200); w3.step(200)
print("cold rebuild vs restored after 200 ticks: max |dx| mm",
      float(np.abs(np.asarray(w2.poses())[0, :3] - np.asarray(w3.poses())[0, :3]).max() * 1e3),
      " x", round(w3.poses()[0][0], 5), "(rim inner 0.395)")
sc4 = Scene(); sc4.add(man, p[:3], p[3:])
fixed = add_static_boxes_to_oracle_scene(sc4, st)
fr = oracles.rapier_run(sc4, 200, fixed=fixed, record_every=200, velocities=[st["bodies"][0]["vel"]],
                        extra={"friction_model": "coulomb"})
print("oracle fixed ids", fixed, "rapier x after 200 ticks", round(fr[-1]["bodies"][0][0], 5))
