"""Whole-pile state probe: which pairs get projected (depth > 0.05 mm), and how deep, over time.
usage (fasttests dir, candidate venv python): python deep_pairs_probe.py STATE BODY [seconds]
BODY: 1-based world body index of the mover."""
import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np
from scenes import load_state, HERE, DT
from lp_scene import Scene

st = load_state(os.path.join(HERE, "states", sys.argv[1]))
body = int(sys.argv[2])
secs = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
if any("vel" in b for b in st["bodies"]):
    w.set_velocities([b["vel"] for b in st["bodies"]])
names = [b["name"] for b in st["bodies"]]
print("mover", body, names[body - 1])
WATCH = [tuple(int(x) for x in p.split("-")) for p in os.environ.get("PAIRS", "").split(",") if p]
for k in WATCH:
    print("pair", k, names[k[0] - 1] if k[0] else "table", names[k[1] - 1])
def deep(th=5e-5):
    out = {}
    for c in w.current_contacts():
        a, b, g = c[0], c[1], c[2]
        if -g > th:
            k = (min(a, b), max(a, b))
            out[k] = max(out.get(k, 0), -g * 1e3)
    return out
d0 = deep()
print("pairs deeper than 0.05 mm at t=0:", len(d0), "; with mover:", {k: round(v, 3) for k, v in d0.items() if body in k})
print("all deep pairs (mm):", sorted(((k, round(v, 3)) for k, v in d0.items()), key=lambda x: -x[1])[:20])
P0 = np.array(w.poses())[:, :3].copy()
for k in range(int(secs / DT / 100)):
    w.step(100)
    d = deep()
    mv = np.linalg.norm(np.array(w.poses())[:, :3] - P0, axis=1) * 1e3
    print(f"t={w.time:.2f} mover {mv[body - 1]:.3f} mm; deep pairs {len(d)}; mover's {[(k, round(v, 3)) for k, v in d.items() if body in k]}; watched {[(k, round(d.get(k, 0), 4), round(float(mv[k[0]-1]) if k[0] else 0, 3), round(float(mv[k[1]-1]), 3)) for k in WATCH]}")
