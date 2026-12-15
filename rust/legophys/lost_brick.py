"""Replay a recorded pile plan (inputs only) and log body BODY each N ticks until
it is lost or the plan ends (perf/sleeping debugging). usage: lost_brick.py PILE_DIR BODY EVERY"""
import json, sys, hashlib, math
from pathlib import Path
import legophys as l
root = Path(sys.argv[1]); body = int(sys.argv[2]); every = int(sys.argv[3])
pile = json.loads((root / 'pile.json').read_text())
plan = sorted(pile['plan'], key=lambda p: p['spawn_time_s'])
pieces = root.parent / 'pieces'
w = None
def log():
    p = w.poses()[body - 1]; v = w.velocities()[body - 1]
    print(w.tick, 'z_mm %.3f' % (p[2] * 1e3), 'v', [round(x * 1e3, 2) for x in v[:3]], 'w', [round(x, 3) for x in v[3:]], 'zero', all(x == 0 for x in v), flush=True)
for p in plan:
    text = (pieces / f"{p['part_id']}.json").read_text()
    while w is not None and p['spawn_time_s'] > w.time + 1e-9:
        w.step(min(every, round((p['spawn_time_s'] - w.time) / w.dt))); log()
    if w is None:
        w = l.World.from_catalog_part(text, xyz=p['spawn_xyz_m'], wxyz=p['spawn_wxyz'])
    else:
        w.add_catalog_part(text, p['spawn_xyz_m'], p['spawn_wxyz'])
