"""Ejection probe: peak horizontal speed of a part over T s from a pre-impact state.
usage: python eject_probe.py STATE PART_ID [T=0.3] [warm SNAPSHOT] | rapier [coulomb]"""
import json, sys, hashlib
import numpy as np
sys.path.insert(0, "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests")
from lp_scene import Scene, DT
st = json.load(open(sys.argv[1])); pid = sys.argv[2]; T = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
i = [k for k, b in enumerate(st["bodies"]) if b["name"] == pid][-1]
mode = sys.argv[4] if len(sys.argv) > 4 else "cold"
n = int(T / DT)
if mode == "rapier":
    import oracles
    sc = Scene()
    for x in st["bodies"]:
        p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
    extra = {"friction_model": "coulomb"} if len(sys.argv) > 5 and sys.argv[5] == "coulomb" else {}
    fr = oracles.rapier_run(sc, n, record_every=1, velocities=[x["vel"] for x in st["bodies"]], extra=extra)
    X = np.array([f["bodies"][i][:3] for f in fr])
    v = np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1) / DT
    print("rapier", extra or "simplified", pid, "peak_hspeed", round(float(v.max()), 3), "final_xy", np.round(X[-1, :2], 4).tolist())
else:
    import legophys
    if mode == "warm":
        w = legophys.World.restore(open(sys.argv[5], "rb").read())
    else:
        sc = Scene()
        for x in st["bodies"]:
            p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
        w = sc.build(); w.set_velocities([x["vel"] for x in st["bodies"]])
    pk = 0.0
    for _ in range(n):
        w.step(1); pk = max(pk, float(np.linalg.norm(np.asarray(w.velocities())[i, :2])))
    print(hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8], mode, pid, "peak_hspeed", round(pk, 3),
          "final_xy", np.round(np.asarray(w.poses())[i, :2], 4).tolist())
