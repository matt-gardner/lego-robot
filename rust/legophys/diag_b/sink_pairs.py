"""Find under-supported pairs: pairs whose depth grows when the F4 projection is off (run with
LEGOPHYS_DIAG_NO_PROJ=1). Prints, per sinking pair, depth t0 -> t, rows/eligible/method at t=1 tick, shapes.
usage (fasttests dir, candidate venv): LEGOPHYS_DIAG_NO_PROJ=1 python sink_pairs.py STATE [ticks]"""
import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np
from scenes import load_state, HERE
from lp_scene import Scene

st = load_state(os.path.join(HERE, "states", sys.argv[1]))
ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 100
sc = Scene()
mans = []
for bb in st["bodies"]:
    p = bb["pose_xyz_wxyz"]
    m = json.load(open(bb["manifest_path"]))
    mans.append(m)
    sc.add(m, p[:3], p[3:])
w = sc.build()
w.set_velocities([bb["vel"] for bb in st["bodies"]])
names = ["table"] + [bb["name"] for bb in st["bodies"]]
def depths():
    d = {}
    for c in w.current_contacts():
        k = (min(c[0], c[1]), max(c[0], c[1]))
        d[k] = max(d.get(k, 0.), -c[2] * 1e3)
    return d
w.step(1)
d0 = depths()
rows = {}
for r in w.cached_pile_contact_geometry():
    k = tuple(sorted(r["pair"]))
    e = rows.setdefault(k, [0, 0, set()])
    e[0] += 1; e[1] += bool(r["solver_eligible"]); e[2].add(tuple(r["subshapes"]))
meth = {tuple(sorted(m[:2])): m[2] for m in w.solver_contact_methods()}
w.step(ticks - 1)
d1 = depths()
out = []
for k, v in d1.items():
    g = v - d0.get(k, 0.)
    if g > 0.1:
        sub = sorted(rows.get(k, [0, 0, set()])[2])
        kinds = []
        for (sa, sb) in sub[:3]:
            ka = "table" if k[0] == 0 else mans[k[0] - 1]["shapes"][sa]["kind"]
            kb = mans[k[1] - 1]["shapes"][sb]["kind"]
            kinds.append(f"{sa}:{ka}/{sb}:{kb}")
        out.append((g, k, d0.get(k, 0.), v, rows.get(k, [0, 0])[:2], meth.get(k), kinds))
for g, k, a, b, rc, m, kinds in sorted(out, reverse=True)[:12]:
    print(f"pair {k} {names[k[0]]}-{names[k[1]]}: depth {a:.3f} -> {b:.3f} mm; t1 rows/elig {rc}; {m}; subshapes {kinds}")
print("sinking pairs:", len(out))
