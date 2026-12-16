"""s54: ticks where a cached row of pair (A,B) is deeper than DEEP mm, with the exact cold depth. usage: s54_over.py A B TICKS [DEEP=0.5]"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
from frozen import load_state, extract
A, B, T = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); DEEP = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
spec = [s for s in json.load(open("harvested.json")) if "s54_0001" in s["state"] and s["target"] == 18][0]
st = load_state(os.path.join("states", spec["state"]))
sc, ids, _ = extract(st, [spec["target"]], frozen=spec["frozen"], dynamic=spec["dynamic"])
w = sc.build()
for t in range(T):
    w.step(1)
    rows = [c for c in w.cached_pile_contact_geometry() if sorted(c["pair"]) == [A, B] and c["solver_eligible"]]
    deep = [r for r in rows if r["signed_gap_m"] * 1e3 < -DEEP]
    if deep:
        exact = [(round(x[2] * 1e3, 4), x[3]) for x in w.current_contacts_with_methods() if sorted(x[:2]) == [A, B]]
        print("T", t + 1, "exact", exact, "deep", [(r["subshapes"], round(r["signed_gap_m"] * 1e3, 3), np.round(r["normal_body1"], 2).tolist(), "%.1e" % np.linalg.norm(r["solver_impulse_world_ns"])) for r in deep][:4])
