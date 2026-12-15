"""Settled-pile solve statistics: sweeps/solve, fraction at cap, solve ms/tick,
last update norm vs max normal impulse; plus max body path (creep).
usage: bench_stop.py PILE_DIR [N]"""
import json, sys, time, hashlib
from pathlib import Path
import numpy as np
import legophys
pile = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 500
p = json.loads((pile / 'pile.json').read_text()); pieces = pile.parent / 'pieces'
w = None
for r, q in zip(p['plan'], p['final_poses_xyzwxyz']):
    t = (pieces / f"{r['part_id']}.json").read_text()
    if w is None: w = legophys.World.from_catalog_part(t, xyz=q[:3], wxyz=q[3:])
    else: w.add_catalog_part(t, q[:3], q[3:])
w.step(round(.5 / w.dt))
s0 = legophys._native.solve_stats()
P0 = np.asarray(w.poses())[:, :3]; path = np.zeros(len(P0)); prev = P0
t0 = time.perf_counter()
for _ in range(N // 10):
    w.step(10); P = np.asarray(w.poses())[:, :3]; path += np.linalg.norm(P - prev, axis=1); prev = P
dt = time.perf_counter() - t0
s1 = legophys._native.solve_stats()
n = s1[0] - s0[0]
print(json.dumps({'native': hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest()[:16], 'bodies': len(p['plan']),
                  'ms_per_tick': dt / N * 1e3, 'solve_ms_per_tick': (s1[3] - s0[3]) / N * 1e3, 'sweeps_per_solve': (s1[1] - s0[1]) / n,
                  'frac_at_cap': (s1[2] - s0[2]) / n, 'last_update_norm': s1[4], 'last_max_normal_impulse': s1[5],
                  'max_path_mm': float(path.max() * 1e3)}))
