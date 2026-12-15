"""s259 cold probe: peak lin/ang speed and final xy of body 73 (19727) and 58 (5065) over 0.6 s from a pre-onset state."""
import json, os, sys
import numpy as np
HERE = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests"
sys.path.insert(0, HERE)
from lp_scene import Scene
import oracles
t = sys.argv[1]
st = json.load(open(f"{HERE}/states/hard068_s259_t{t}.json"))
sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
V0 = [x["vel"] for x in st["bodies"]]
ids = (73, 58)
if len(sys.argv) > 2 and sys.argv[2] == "rapier":
    fr = oracles.rapier_run(sc, 300, record_every=1, velocities=V0)
    X = np.array([[f["bodies"][i - 1][:3] for i in ids] for f in fr])
    v = np.linalg.norm(np.diff(X, axis=0), axis=2) / 0.002
    print("rapier", t, {i: (round(float(v[:, k].max()), 3), np.round(X[-1, k], 4).tolist()) for k, i in enumerate(ids)})
else:
    w = sc.build()
    hv = hasattr(w, "set_velocities")
    if hv:
        w.set_velocities(V0)
    pk = {i: [0, 0] for i in ids}
    for _ in range(300):
        w.step(1); V = np.asarray(w.velocities())
        for i in ids:
            pk[i][0] = max(pk[i][0], float(np.linalg.norm(V[i - 1, :3]))); pk[i][1] = max(pk[i][1], float(np.linalg.norm(V[i - 1, 3:])))
    P = np.asarray(w.poses())
    import legophys, hashlib
    print("legophys", hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8], "vel", hv, t,
          {i: (round(pk[i][0], 3), round(pk[i][1], 1), np.round(P[i - 1, :3], 4).tolist()) for i in ids})
