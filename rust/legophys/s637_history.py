"""When did 3497<->u9386 (s637) form? Cold pair depth over the generation recording.
usage: s637_history.py WHEELDIR [stride]"""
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
P, T, ids = z["poses_xyzwxyz"], z["time_s"], list(z["part_ids"])
mans = [json.load(open(b["manifest_path"])) for b in st["bodies"]]
print(len(mans), P.shape, ids[28], ids[33], mans[28]["part_id"], mans[33]["part_id"])
off = 0 if len(ids) == len(mans) else len(ids) - len(mans)
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 10
for f in range(0, len(T), stride):
    sc = Scene()
    for k, m in enumerate(mans):
        p = P[f, k + off]
        if not (np.all(np.isfinite(p)) and abs(np.linalg.norm(p[3:]) - 1) < 1e-6):
            p = np.array([5.0 + k, 5.0, 1.0, 1, 0, 0, 0])
        sc.add(m, p[:3], p[3:])
    w = sc.build()
    d = max([-g for a, c, g in w.current_contacts() if {a, c} == {29, 34}] + [0.0]) * 1e3
    print("frame %d t %.3f depth_mm %.3f  z3497 %.2f z9386 %.2f" % (f, T[f], d, P[f, 28 + off, 2] * 1e3, P[f, 33 + off, 2] * 1e3))
