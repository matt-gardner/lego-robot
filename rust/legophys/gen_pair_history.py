"""Cold pair depth of two bodies (0-based) over a generation recording.
usage: gen_pair_history.py WHEELDIR ATTEMPT_DIR I J [stride] [f0] [f1]"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.environ.get("FT", "/workspace/wt-ft-suite3/rust/legophys/fasttests"))
import numpy as np
from lp_scene import Scene
dd, I, J = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 10
d = json.load(open(os.path.join(dd, "pile.json")))
z = np.load(os.path.join(dd, "generation-poses.npz"))
P, T = z["poses_xyzwxyz"], z["time_s"]
f0 = int(sys.argv[6]) if len(sys.argv) > 6 else 0
f1 = int(sys.argv[7]) if len(sys.argv) > 7 else len(T)
mans = [json.load(open(os.path.join(dd, "..", "pieces", pl["part_id"] + ".json"))) for pl in d["plan"]]
print(mans[I]["part_id"], mans[J]["part_id"], len(T))
for f in range(f0, f1, stride):
    if not all(np.all(np.isfinite(P[f, k])) for k in (I, J)):
        continue
    sc = Scene()
    for k in (I, J):
        p = P[f, k]
        sc.add(mans[k], p[:3], p[3:])
    w = sc.build()
    cs = [(a, c, g, m) for a, c, g, m in w.current_contacts_with_methods() if {a, c} == {1, 2}]
    dmm = max([-g for a, c, g, m in cs] + [0.0]) * 1e3
    print("frame %d t %.3f depth %.3f %s  zI %.2f zJ %.2f" % (f, T[f], dmm, cs[0][3] if cs else "", P[f, I, 2] * 1e3, P[f, J, 2] * 1e3))
