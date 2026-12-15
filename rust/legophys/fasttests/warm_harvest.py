"""Warm harvest: restore a SAME-BUILD pile snapshot (velocities + warm start kept), run S seconds,
rank creeping bodies, and run the Rapier reference on the whole pile from the same poses AND
velocities. A body is a candidate when legophys moves it > LIMIT while Rapier holds it.

usage: python warm_harvest.py SNAPSHOT PILE_DIR NATIVE_SHA OUT.jsonl   (env S=1.0 K=8 LIMIT=0.2)
Refuses to restore unless the loaded native sha equals NATIVE_SHA (no cross-build restores).
"""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import legophys
import oracles
from lp_scene import DT, Scene

S = float(os.environ.get("S", 1.0))
K = int(os.environ.get("K", 8))
LIMIT = float(os.environ.get("LIMIT", 0.2))


def main():
    snap, pile_dir, expect, out = sys.argv[1:5]
    native = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
    if native != expect:
        sys.exit(f"native {native[:12]} != {expect[:12]}: refusing cross-build restore")
    w = legophys.World.restore(open(snap, "rb").read())
    parts = json.load(open(os.path.join(pile_dir, "manifest.json")))["parts"]
    props = w.body_mass_properties()
    names = [p["name"].split("#")[0] for p in props]
    P0, V0 = np.array(w.poses()), np.array(w.velocities())
    t0 = time.time()
    traj = [P0[:, :3]]
    for _ in range(int(S / DT) // 25):
        w.step(25)
        traj.append(np.array(w.poses())[:, :3])
    lego_wall = time.time() - t0
    traj = np.array(traj)
    lego_move = np.linalg.norm(traj - traj[0], axis=2).max(0) * 1e3
    sc = Scene()
    for (pose, name) in zip(P0, names):
        sc.add(json.load(open(parts[name]["manifest"])), pose[:3], pose[3:])
    t1 = time.time()
    fr = oracles.rapier_run(sc, int(S / DT), fixed=(), record_every=25, velocities=list(V0))
    R = np.array([[b[:3] for b in f["bodies"]] for f in fr])
    rap_move = np.linalg.norm(R - R[0], axis=2).max(0) * 1e3
    rap_wall = time.time() - t1
    order = np.argsort(-lego_move)[:K]
    with open(out, "a") as f:
        for i in order:
            row = {"snapshot": snap, "native_sha256": native, "tick": w.tick, "body": int(i) + 1, "name": names[i],
                   "lego_mm": float(lego_move[i]), "rapier_mm": float(rap_move[i]),
                   "candidate": bool(lego_move[i] > LIMIT and rap_move[i] < LIMIT),
                   "lego_wall_s": lego_wall, "rapier_wall_s": rap_wall, "bodies": len(names), "seconds": S}
            f.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("body", "name", "lego_mm", "rapier_mm", "candidate")}))
    print("lego wall", round(lego_wall, 1), "rapier wall", round(rap_wall, 1), "rapier median move mm",
          round(float(np.median(rap_move)), 4), "lego median", round(float(np.median(lego_move)), 4))


if __name__ == "__main__":
    main()
