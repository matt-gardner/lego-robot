"""Phantom-vs-real check for a pile's deepest overlap: restore world.snapshot on its own build, query the deepest
pair at the snapshot and every tick for N ticks; real = persistent depth with method; phantom = single-tick spikes.
usage: python phantom_check.py PILE_DIR [N=200]"""
import json, sys, hashlib
import numpy as np
import legophys
d = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
pj = json.load(open(d + "/pile.json"))
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
assert nat == pj["engine"]["native_sha256"], "wrong build"
w = legophys.World.restore(open(d + "/world.snapshot", "rb").read())
names = [p["name"] for p in w.body_mass_properties()]
def deep():
    rows = w.current_contacts_with_methods() if hasattr(w, "current_contacts_with_methods") else [(a, b, g, "?") for a, b, g in w.current_contacts()]
    r = min(rows, key=lambda r: r[2])
    return (names[r[0] - 1] if r[0] else "table", names[r[1] - 1], round(-r[2] * 1e3, 3), r[3])
d0 = deep(); P0 = np.asarray(w.poses())
series = []
for _ in range(N):
    w.step(1); series.append(deep())
pair_d = [s[2] for s in series if (s[0], s[1]) == (d0[0], d0[1])]
deep_ticks = sum(1 for s in series if s[2] > 1.0)
move = float(np.abs(np.asarray(w.poses())[:, :3] - P0[:, :3]).max() * 1e3)
print(json.dumps({"pile": d, "recorded_mm": pj["deepest_overlap_mm"], "at_snapshot": d0, "ticks_gt_1mm": deep_ticks, "of": N,
                  "pair_depth_min_max": [min(pair_d, default=None), max(pair_d, default=None)], "max_body_move_mm": move,
                  "worst_in_window": max(series, key=lambda s: s[2])}))
