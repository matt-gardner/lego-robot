"""Onset log: replay pile plan to T, sampling every step; print each pair's first
time beyond 0.1 mm, with both bodies' speeds then and 0.02 s before."""
import json, pathlib, sys
import legophys as l
PIECES = pathlib.Path("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces")
pile = json.loads(pathlib.Path(sys.argv[1]).read_text()); T = float(sys.argv[2])
plan = sorted([(i, e) for i, e in enumerate(pile["plan"]) if e["spawn_time_s"] <= T], key=lambda x: (x[1]["spawn_time_s"], x[0]))
w, body, seen, hist = None, {}, {}, []
def spd(b):
    v = w.velocities()[b - 1]; return round(sum(x * x for x in v[:3]) ** .5, 3)
def check():
    inv = {v: k for k, v in body.items()}
    hist.append({b: spd(b) for b in body.values()})
    del hist[:-12]
    for a, d, g in w.current_contacts():
        key = (inv.get(a, "T"), inv[d])
        if g < -1e-4 and key not in seen:
            before = hist[0]
            seen[key] = (round(w.time, 3), round(g * 1e3, 3), [spd(x) if x else 0 for x in (a, d)], [before.get(x, 0) if x else 0 for x in (a, d)])
            print(key, seen[key], [pile["plan"][k]["part_id"] if k != "T" else "table" for k in key], flush=True)
for i, e in plan:
    while w is not None and w.time < e["spawn_time_s"] - 1e-9:
        w.step(1); check()
    text = (PIECES / f"{e['part_id']}.json").read_text()
    if w is None:
        w = l.World.from_catalog_part(text, xyz=e["spawn_xyz_m"], wxyz=e["spawn_wxyz"]); body[i] = 1
    else:
        body[i] = w.add_catalog_part(text, e["spawn_xyz_m"], e["spawn_wxyz"])
while w.time < T - 1e-9:
    w.step(1); check()
