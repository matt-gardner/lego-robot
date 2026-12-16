"""s110 warm snapshot: max speed of body 93 over 200 ticks, with FACE_CLIP log to stderr.
usage (candidate venv): LEGOPHYS_DIAG_FACE_CLIP_LOG=1 python s110_fc.py"""
import numpy as np, legophys
w = legophys.World.restore(open("/mnt/dockyard/lego-robot-data/outputs/pile-ejection-f4e-001/pre-onset-tick15000.snapshot", "rb").read())
import sys
vmax = 0.
for t in range(200):
    w.step(1)
    v = np.asarray(w.velocities()) if hasattr(w, "velocities") else None
    P = np.asarray(w.poses())
    if t == 0:
        P0 = P.copy()
    if v is not None:
        s = float(np.linalg.norm(v[92][:3]))
        if s > vmax:
            vmax = s; print("tick", t, "speed body93", s, file=sys.stderr)
print("vmax", vmax, "disp mm", float(np.linalg.norm(P[92][:3] - P0[92][:3]) * 1e3))
