"""Static-box smoke tests. usage: static_box_check.py WHEELDIR"""
import json, math, os, sys
sys.path.insert(0, sys.argv[1])
FT = os.environ.get("FT", "/workspace/wt-ft-suite2/rust/legophys/fasttests")
sys.path.insert(0, FT)
import numpy as np
import legophys
from lp_scene import Scene, TABLE_Z, box

w0 = legophys.World.from_catalog_part(json.dumps(box("probe", [0.004, 0.004, 0.004])), xyz=[0, 0, 0.5], wxyz=[1, 0, 0, 0])
print("table_extents", w0.table_extents())

# 1. bar 30374 rolling at 0.3 m/s (+x) into a 15 mm tall wall at x = 60 mm.
PIECE = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/seed_00745/pieces/30374.json"
m = json.load(open(PIECE)); r = m["shapes"][0]["radius_m"]
q = [math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0, 0]
sc = Scene(); sc.add(m, [0.0, 0.016, TABLE_Z + r + 5e-6], q)
w = sc.build()
wall = w.add_static_box([0.060 + 0.0025, 0.0, TABLE_Z + 0.0075], [0.0025, 0.05, 0.0075], [1, 0, 0, 0])
om = 0.3 / r
axis = np.array([0, 1.0, 0])
w.set_velocities([[0.3, 0, 0] + list(om * axis)])
xs, vs = [], []
for t in range(1000):
    w.step(1)
    P = np.array(w.poses())[0]; V = np.array(w.velocities())[0]
    xs.append(P[0]); vs.append(np.linalg.norm(V[:3]))
ids = {c[0] for c in w.contacts()} | {c[1] for c in w.contacts()}
print("wall id", wall, "contacts ids", sorted(ids), "methods", w.solver_contact_methods())
print("bar max x mm %.3f (wall face at 60.0, bar radius %.1f); final speed %.4f m/s" % (max(xs) * 1e3, r * 1e3, vs[-1]))
deep = max([-g for a, c, g in w.current_contacts()] + [0]) * 1e3
print("deepest cold overlap mm %.4f" % deep, [(a, c, round(g * 1e3, 4)) for a, c, g in w.current_contacts()])

# 2. snapshot round trip with the wall.
blob = w.save(); w2 = legophys.World.restore(blob)
print("restore statics", w2.static_boxes())
w.step(200); w2.step(200)
print("round-trip identical:", np.array_equal(np.array(w.poses()), np.array(w2.poses())))

# 3. box resting against a wall (pushed by gravity on a 10 deg tilt? -> plain: leaning box contact)
sc = Scene(); sc.add(box("cube", [0.004, 0.004, 0.004]), [0.0, 0, TABLE_Z + 0.004 + 2e-6], [1, 0, 0, 0])
w = sc.build()
w.add_static_box([0.004 + 0.002 + 1e-6, 0, TABLE_Z + 0.01], [0.002, 0.02, 0.01], [1, 0, 0, 0])
w.set_velocities([[0.05, 0, 0, 0, 0, 0]])
w.step(500)
p0 = np.array(w.poses())[0].copy(); w.step(1000); p1 = np.array(w.poses())[0]
print("box against wall: creep over 2 s mm %.6f, x mm %.4f" % (np.linalg.norm(p1[:3] - p0[:3]) * 1e3, p1[0] * 1e3))
