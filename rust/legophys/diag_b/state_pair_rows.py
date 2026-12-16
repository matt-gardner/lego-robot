"""Rows of one pair in a whole-pile state over time (cached pile contact geometry + solver impulses).
usage (fasttests dir, candidate venv): python state_pair_rows.py STATE A B [ticks...]"""
import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np
from scenes import load_state, HERE
from lp_scene import Scene

st = load_state(os.path.join(HERE, "states", sys.argv[1]))
a, b = int(sys.argv[2]), int(sys.argv[3])
ticks = [int(x) for x in sys.argv[4:]] or [1, 2, 10, 100, 400]
sc = Scene()
for bb in st["bodies"]:
    p = bb["pose_xyz_wxyz"]
    sc.add(json.load(open(bb["manifest_path"])), p[:3], p[3:])
w = sc.build()
w.set_velocities([bb["vel"] for bb in st["bodies"]])
done = 0
for t in ticks:
    w.step(t - done); done = t
    rows = [r for r in w.cached_pile_contact_geometry() if set(r["pair"]) == {a, b}]
    meth = [m for m in w.solver_contact_methods() if {m[0], m[1]} == {a, b}]
    deep = [(-c[2] * 1e3) for c in w.current_contacts() if {c[0], c[1]} == {a, b}]
    print(f"tick {t}: rows {len(rows)} eligible {sum(r['solver_eligible'] for r in rows)} methods {meth} current_contacts depth mm {np.round(deep, 4).tolist()}")
    for r in rows[:12]:
        J = np.array(r["solver_impulse_world_ns"]); n = np.array(r["normal_body1"])
        print(f"    pair {r['pair']} sub {r['subshapes']} gap_um {r['signed_gap_m']*1e6:.2f} elig {r['solver_eligible']} n1 {np.round(n, 3).tolist()} |J| {np.linalg.norm(J):.3e} J.n {float(J @ n):.3e}")
