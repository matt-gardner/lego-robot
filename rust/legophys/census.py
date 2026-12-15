"""Sleep/awake census for a bench pile: per 25 ticks, number of zero-velocity
(sleeping) bodies, the fastest bodies, and wall ms/tick. usage: census.py PILE_DIR"""
import json, math, sys, time
from pathlib import Path
import legophys
pile = Path(sys.argv[1]); p = json.loads((pile / 'pile.json').read_text()); pieces = pile.parent / 'pieces'; w = None
for r, q in zip(p['plan'], p['final_poses_xyzwxyz']):
    t = (pieces / f"{r['part_id']}.json").read_text()
    w = legophys.World.from_catalog_part(t, xyz=q[:3], wxyz=q[3:]) if w is None else (w.add_catalog_part(t, q[:3], q[3:]) and w) or w
for k in range(30):
    t0 = time.perf_counter(); w.step(25); ms = (time.perf_counter() - t0) / 25 * 1e3
    v = w.velocities(); z = sum(1 for x in v if all(c == 0 for c in x))
    fast = sorted(((math.hypot(*x[:3]), math.hypot(*x[3:]), i) for i, x in enumerate(v)), reverse=True)[:3]
    print(w.tick, 'asleep', z, len(v), 'ms %.2f' % ms, 'top', [(round(a, 3), round(b, 4), i) for a, b, i in fast])
