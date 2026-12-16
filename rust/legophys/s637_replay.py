"""Replay s637 from a recorded generation frame (poses only, zero velocity) and track 3497<->u9386.
usage: s637_replay.py WHEELDIR FRAME TICKS [every]"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
FT = "/workspace/wt-ft-suite3/rust/legophys/fasttests"
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state
from lp_scene import Scene
D = "/mnt/dockyard/lego-robot-data/outputs/pile-check80-4b480c1-v26/seed_00637/failed_attempt_s637_0001"
st = load_state(os.path.join(FT, "states", "c80b4_end_seed_00637.json"))
z = np.load(os.path.join(D, "generation-poses.npz"))
P = z["poses_xyzwxyz"]
mans = [json.load(open(b["manifest_path"])) for b in st["bodies"]]
f, T = int(sys.argv[2]), int(sys.argv[3])
every = int(sys.argv[4]) if len(sys.argv) > 4 else 10
ROWS = os.environ.get("ROWS")
def scene(f):
    sc = Scene()
    for k, m in enumerate(mans):
        p = P[f, k]
        if not (np.all(np.isfinite(p)) and abs(np.linalg.norm(p[3:]) - 1) < 1e-6):
            p = np.array([5.0 + k, 5.0, 1.0, 1, 0, 0, 0])
        sc.add(m, p[:3], p[3:])
    return sc
w = scene(f).build()
for t in range(T):
    w.step(1)
    if (t + 1) % every == 0:
        d = max([-g for a, c, g in w.current_contacts() if {a, c} == {29, 34}] + [0.0]) * 1e3
        v = np.array(w.velocities())[33]
        print("tick %d depth %.3f v9386 %.1f mm/s w %.2f" % (t + 1, d, np.linalg.norm(v[:3]) * 1e3, np.linalg.norm(v[3:])))
        if ROWS:
            for r in w.cached_pile_contact_geometry():
                if 34 in r["pair"]:
                    print("   ", r["pair"], r["subshapes"], np.round(r["normal_body1"], 3).tolist(),
                          "gap %.4f" % (r["signed_gap_m"] * 1e3), "imp %.2e" % np.linalg.norm(r["solver_impulse_world_ns"]), r["solver_eligible"])
