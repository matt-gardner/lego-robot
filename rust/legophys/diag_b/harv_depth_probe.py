"""Harvested-scene probe: target motion + its contact depths over time.
usage (fasttests dir, candidate venv python): python harv_depth_probe.py STATE TARGET DYN(comma) FROZEN(comma) [seconds]
env passes through to legophys (LEGOPHYS_DEPTH etc.)."""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from scenes import load_state, extract, HERE, DT

st = load_state(os.path.join(HERE, "states", sys.argv[1]))
target = int(sys.argv[2])
dyn = [int(x) for x in sys.argv[3].split(",") if x]
fro = [int(x) for x in sys.argv[4].split(",") if x]
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
sc, ids, _ = extract(st, [target], frozen=fro, dynamic=dyn)
w = sc.build()
i = ids[target]
p0 = np.array(w.poses())[i - 1][:3].copy() if len(w.poses()) < max(ids.values()) + 1 else np.array(w.poses())[i][:3].copy()
def deep(w):
    rows = [c for c in w.current_contacts() if i in (c[0], c[1])]
    return sorted([((c[1] if c[0] == i else c[0]), round(-c[2] * 1e3, 4)) for c in rows if c[2] < 0], key=lambda x: -x[1])[:6]
print("target", target, "-> body", i, "dynamic", [ids.get(d) for d in dyn])
print("t=0 penetrating partners (body, mm):", deep(w))
P0 = np.array(w.poses())
for k in range(int(secs / DT / 50)):
    w.step(50)
    P = np.array(w.poses())
    d = (P[:, :3] - P0[:, :3]) * 1e3
    mv = np.linalg.norm(d, axis=1)
    if k % 4 == 3:
        top = np.argsort(-mv)[:3]
        print(f"t={w.time:.2f} target moved {mv[i]:.3f} mm dir {np.round(d[i] / max(mv[i], 1e-12), 2)}  top {[(int(j), round(float(mv[j]), 3)) for j in top]}  deep {deep(w)[:3]}")
