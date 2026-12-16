"""Replay a generation attempt from recorded frame F (finite-difference velocities) and track one body.
usage: gen_replay.py WHEELDIR ATTEMPT_DIR FRAME BODY(0-based) TICKS [every]"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.environ.get("FT", "/workspace/wt-ft-suite3/rust/legophys/fasttests"))
import numpy as np
from lp_scene import Scene
dd, f, b, T = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
every = int(sys.argv[6]) if len(sys.argv) > 6 else 10
d = json.load(open(os.path.join(dd, "pile.json")))
z = np.load(os.path.join(dd, "generation-poses.npz"))
P, Tm = z["poses_xyzwxyz"], z["time_s"]
def qmul(a, c):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = c
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
sc, vel = Scene(), []
for k, pl in enumerate(d["plan"]):
    m = json.load(open(os.path.join(dd, "..", "pieces", pl["part_id"] + ".json")))
    p, q = P[f, k], P[f + 1, k]
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
        sc.add(m, [5.0 + k, 5.0, 1.0], [1, 0, 0, 0]); vel.append([0] * 6); continue
    h = Tm[f + 1] - Tm[f]
    dq = qmul(q[3:], p[3:] * np.array([1, -1, -1, -1]))
    if dq[0] < 0: dq = -dq
    ang = 2 * np.arctan2(np.linalg.norm(dq[1:]), dq[0])
    ax = dq[1:] / (np.linalg.norm(dq[1:]) + 1e-30)
    sc.add(m, p[:3], p[3:]); vel.append(list((q[:3] - p[:3]) / h) + list(ax * ang / h))
w = sc.build(); w.set_velocities(vel)
for t in range(T):
    w.step(1)
    if (t + 1) % every == 0:
        x = np.array(w.poses())[b]; v = np.array(w.velocities())[b]
        print("tick %d z %.2f mm xyz %s speed %.3f" % (t + 1, x[2] * 1e3, np.round(x[:3] * 1e3, 1), np.linalg.norm(v[:3])))
        if os.environ.get("ROWS"):
            meth = {tuple(sorted(m_[:2])): m_[2] for m_ in w.solver_contact_methods() if b + 1 in m_[:2]}
            for r in w.cached_pile_contact_geometry():
                if b + 1 in r["pair"] and r["signed_gap_m"] < 1e-3:
                    print("   ", r["pair"], r["subshapes"], meth.get(tuple(sorted(r["pair"])), "?")[:14], np.round(r["normal_body1"], 3).tolist(),
                          np.round(np.array(r["point_body1_m"]) * 1e3, 1).tolist(), "gap %.3f imp %.2e %s" % (
                              r["signed_gap_m"] * 1e3, np.linalg.norm(r["solver_impulse_world_ns"]), r["solver_eligible"]))
            print("   axis", np.round(np.array(w.poses())[b][3:], 3).tolist(), "w", np.round(v[3:], 2).tolist())
