"""First mover + contact-set trace for a cold re-judge state.
usage: first_mover.py STATE.json [seconds=2] ; env THR_MM (default 0.05)
Prints per-body onset tick (|x - x0| > THR), the first movers, and their
contact sets (partner, gap um) at t=0, just before onset, and at onset."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lp_scene import Scene, DT
from frozen import apply_static_boxes

st = json.load(open(sys.argv[1]))
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
thr = float(os.environ.get("THR_MM", "0.05"))
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
apply_static_boxes(w, st)
w.set_velocities([b["vel"] for b in st["bodies"]])
names = [b["name"] for b in st["bodies"]]
X0 = np.asarray(w.poses())[:, :3].copy()
n = int(secs / DT)
onset = np.full(len(X0), -1)
def rows(w):
    """Solver-eligible rows (incl. speculative positive-gap rows inside the skin), as (a, b, gap_m). current_contacts()
    lists only active contacts and is empty before the first step, so it under-reports support."""
    return [(r["pair"][0], r["pair"][1], r["signed_gap_m"]) for r in w.cached_pile_contact_geometry() if r["solver_eligible"]]


contacts = {}
hist = {}
for t in range(1, n + 1):
    w.step(1)
    if t == 1:
        contacts[0] = rows(w)   # "t0" = rows of the first tick (none exist before a step)
    d = np.linalg.norm(np.asarray(w.poses())[:, :3] - X0, axis=1) * 1e3
    new = np.where((onset < 0) & (d > thr))[0]
    if len(new):
        onset[new] = t
        contacts[t] = rows(w)
        hist[t] = d.copy()
    if t % 5 == 0 or t < 50:
        contacts[t] = contacts.get(t) or rows(w)
moved = [(int(onset[i]), i + 1, names[i]) for i in range(len(X0)) if onset[i] >= 0]
moved.sort()
print("final disp mm max %.3f body %d" % (d.max(), d.argmax() + 1), names[d.argmax()])
print("onset order (tick, body, name):", moved[:12])
if not moved:
    sys.exit()
first = moved[0][0]
movers = {b for t, b, _ in moved if t <= first + 25}


def cs(c, bodies):
    out = {}
    for a, b, g in c:
        for x, y in ((a, b), (b, a)):
            if x in bodies:
                out.setdefault(x, {}).setdefault(y, []).append(round(g * 1e6, 1))
    return out


prev = max(k for k in contacts if k < first)
for label, k in (("t0", 0), ("pre%d" % prev, prev), ("onset%d" % first, first)):
    print(label)
    for x, m in sorted(cs(contacts[k], movers).items()):
        print("  body", x, names[x - 1] if x else "table", {y: (sorted(v)[:3], len(v)) for y, v in sorted(m.items())})
