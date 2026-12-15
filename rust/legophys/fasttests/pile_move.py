"""Whole-pile cold repro of a mover (2nd-second motion) on the running wheel. usage: python pile_move.py STATE BODY"""
import json, sys, hashlib
import numpy as np
sys.path.insert(0, "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests")
from lp_scene import Scene
import legophys
st = json.load(open(sys.argv[1])); i = int(sys.argv[2]) - 1
sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); w.set_velocities([x["vel"] for x in st["bodies"]])
X = []
for _ in range(40):
    w.step(25); X.append(np.asarray(w.poses())[:, :3])
X = np.array(X); mv = np.linalg.norm(X[20:] - X[19], axis=2).max(0) * 1e3
print(hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8], sys.argv[1].split("/")[-1], st["bodies"][i]["name"],
      "mover", round(float(mv[i]), 3), "median", round(float(np.median(mv)), 4))
