"""Export a same-build World snapshot into a portable, build-independent pile-state JSON.

Usage: python export_state.py SNAPSHOT PILE_DIR(with manifest.json) EXPECTED_NATIVE_SHA OUT.json [TARGET_ID]
Refuses to restore unless the loaded native .so sha256 equals EXPECTED_NATIVE_SHA.
"""
import hashlib
import json
import sys

import legophys
from frozen import state_static_boxes

snap, pile_dir, expect, out = sys.argv[1:5]
target = int(sys.argv[5]) if len(sys.argv) > 5 else None
native = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
if native != expect:
    sys.exit(f"native {native} != expected {expect}; refusing to restore")
w = legophys.World.restore(open(snap, "rb").read())
parts = json.load(open(f"{pile_dir}/manifest.json"))["parts"]
props = w.body_mass_properties()
bodies = []
for i, (pose, vel, pr) in enumerate(zip(w.poses(), w.velocities(), props)):
    name = pr["name"].split("#")[0]
    bodies.append({"id": i + 1, "name": name, "manifest_path": parts[name]["manifest"],
                   "manifest_sha256": parts[name]["sha256"], "pose_xyz_wxyz": list(pose), "vel": list(vel)})
json.dump({"schema": "fasttests-pile-state-v1", "source_snapshot": snap, "native_sha256": native,
           "tick": w.tick, "pile_dir": pile_dir, "target": target, "bodies": bodies,
           "static_boxes": state_static_boxes(w)}, open(out, "w"), indent=1)
print("wrote", out, len(bodies), "bodies tick", w.tick)
