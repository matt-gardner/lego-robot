"""Whole-pile cold from an exported state for T ticks (diag-log driver). usage (fasttests dir): state_ticks.py STATE.json T"""
import json, sys
sys.path.insert(0, ".")
from scenes import Scene, load_state, apply_static_boxes
st = load_state(sys.argv[1])
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
apply_static_boxes(w, st)
w.set_velocities([b["vel"] for b in st["bodies"]])
w.step(int(sys.argv[2]))
