"""Is World.restore on this build really warm? Compare 2 s of pose trajectory from World.restore(snapshot) against a
cold rebuild from the same snapshot's poses + velocities (+ static boxes). Identical => restore is effectively cold.
usage: python restore_vs_cold.py SNAPSHOT_DIR"""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legophys
from lp_scene import Scene
d = sys.argv[1]
snap = open(os.path.join(d, "world.snapshot"), "rb").read()
w = legophys.World.restore(snap)
names = [p["name"].split("#")[0] for p in w.body_mass_properties()]
pieces = os.path.join(os.path.dirname(d), "pieces")
P0, V0 = np.asarray(w.poses()), np.asarray(w.velocities())
sc = Scene()
for n, p in zip(names, P0):
    sc.add(json.load(open(os.path.join(pieces, n + ".json"))), list(p[:3]), list(p[3:7]))
c = sc.build()
for sb in (w.static_boxes() if hasattr(w, "static_boxes") else []):
    c.add_static_box(list(sb[1]), list(sb[2]), list(sb[3]), sb[4])
c.set_velocities([list(v) for v in V0])
def run(x):
    out = []
    for _ in range(20):
        x.step(50); out.append(np.asarray(x.poses())[:, :3].copy())
    return np.array(out)
A, B = run(w), run(c)
diff = float(np.abs(A - B).max() * 1e3)
print(json.dumps({"native": hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8], "dir": d,
                  "max_traj_diff_mm": diff, "restored_identical_to_cold": diff < 1e-9,
                  "static_boxes": str(w.static_boxes())[:200] if hasattr(w, "static_boxes") else None}))
