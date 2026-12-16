"""Rapier-Coulomb resting penetration of a part against the table, from a pile's final poses (cold, 1 s).
usage: python rapier_rest_depth.py PILE_DIR PART_ID [ticks=500]"""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracles
from lp_scene import Scene
d, pid = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 500
pj = json.load(open(os.path.join(d, "pile.json")))
pieces = os.path.join(os.path.dirname(d), "pieces")
sc = Scene()
for p, ps in zip(pj["plan"], pj["final_poses_xyzwxyz"]):
    sc.add(json.load(open(os.path.join(pieces, p["part_id"] + ".json"))), ps[:3], ps[3:])
i = [k for k, p in enumerate(pj["plan"]) if p["part_id"] == pid][0]
cap = {}; real = subprocess.run
def fake(*a, **k):
    r = real(*a, **k); cap["e"] = r.stderr; return r
subprocess.run = fake
oracles.rapier_run(sc, n, fixed=(), record_every=n, velocities=pj.get("final_velocities"),
                   extra={"friction_model": "coulomb", "dump_body": i, "dump_ticks": n})
subprocess.run = real
ticks = [json.loads(l) for l in cap["e"].splitlines() if l.startswith("{")]
last = ticks[-1]
tab = [r for r in last["rows"] if r["other"] < 0]
print(json.dumps({"part": pid, "body": i + 1, "tick": last["tick"],
                  "rapier_table_min_dist_mm": round(min([r["dist"] for r in tab] or [0]) * 1e3, 5),
                  "rapier_any_min_dist_mm": round(min([r["dist"] for r in last["rows"]] or [0]) * 1e3, 5),
                  "n_table_points": len(tab)}))
