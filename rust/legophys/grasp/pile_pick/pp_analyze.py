import json, sys
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pile_pick import quat_rot

d = np.load(sys.argv[1], allow_pickle=True)
T = int(d["target"]); t = d["t"]; ph = d["phase"]; B = d["bodies"]; L = d["links"]


def rel(link, body):
    R = quat_rot(link[3:]); return R.T @ (body[:3] - link[:3]), R.T @ quat_rot(body[3:])


idx = [i for i, p in enumerate(ph) if p in ("lift", "transport", "place")]
p0, R0 = rel(L[idx[0]][4], B[idx[0]][T])
slip = []
for i in idx:
    p, R = rel(L[i][4], B[i][T])
    ang = np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))
    slip.append((ph[i], float(np.linalg.norm(p - p0) * 1e3), float(ang)))
for name in ("lift", "transport", "place"):
    s = [x for x in slip if x[0] == name]
    print(f"slip vs gripper frame during {name}: max {max(x[1] for x in s):.3f} mm, {max(x[2] for x in s):.3f} deg")
# neighbour motion by phase: max per-frame speed-ish displacement between consecutive frames
n = B.shape[1]; mask = np.arange(n) != T
step = np.linalg.norm(np.diff(B[:, :, :3], axis=0), axis=2)[:, mask] * 1e3
for name in dict.fromkeys(ph[1:]):
    sel = [i for i in range(len(step)) if ph[i + 1] == name]
    print(f"phase {name:10s} t {t[sel[0]+1]:.2f}-{t[sel[-1]+1]:.2f}s  neighbours: max frame step {step[sel].max():.3f} mm, "
          f"parts moving >0.1mm/frame {int((step[sel].max(0) > 0.1).sum())}, cumulative max {np.linalg.norm(B[sel[-1]+1][:, :3]-B[sel[0]][:, :3], axis=1)[mask].max()*1e3:.2f} mm")
# jitter: count sign reversals of z velocity for moved parts at rest phase
r = [i for i, p in enumerate(ph) if p == "rest"]
print("rest phase max neighbour motion mm:", float(np.linalg.norm(B[r[-1]][:, :3] - B[r[0]][:, :3], axis=1)[mask].max() * 1e3))
