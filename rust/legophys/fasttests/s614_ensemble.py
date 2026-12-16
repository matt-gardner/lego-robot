"""s614 chaos discriminator: 6565 motion in the 2nd second over tiny perturbations of a far part.
usage (fasttests dir, wheel venv): python s614_ensemble.py [n=5]"""
import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np
from scenes import load_state, HERE
from lp_scene import Scene

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-9
st = load_state(os.path.join(HERE, "states", "c80b4_end_seed_00614.json"))
P = np.array([b["pose_xyz_wxyz"] for b in st["bodies"]], dtype=float)
far = int(os.environ["BODY"]) - 1 if os.environ.get("BODY") else int(np.argmax(np.linalg.norm(P[:, :3] - P[25, :3], axis=1)))
out = []
for k in range(n):
    sc = Scene()
    for i, b in enumerate(st["bodies"]):
        p = list(b["pose_xyz_wxyz"])
        if i == far:
            p[0] += k * scale
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    w.set_velocities([b["vel"] for b in st["bodies"]])
    X = []
    for _ in range(40):
        w.step(25)
        X.append(np.asarray(w.poses())[:, :3])
    X = np.array(X)
    mv = np.linalg.norm(X[20:] - X[19], axis=2).max(0) * 1e3
    out.append(float(mv[25]))
    print(f"perturb {k * scale:.1e} m on body {far + 1} ({st['bodies'][far]['name']}): 6565 {mv[25]:.3f} mm", flush=True)
print("spread", round(min(out), 3), round(max(out), 3))
