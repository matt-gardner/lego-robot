"""Settled-pile solve cost + creep: loads final poses (zero velocity), warms 0.5 s,
then N ticks. Reports ms/tick, stage ms (if stage_seconds exists), sweeps/solve and
block counters (if solver_counters exists), and max body path over the N ticks.
usage: bench_solve.py PILE_DIR [N]"""
import json, sys, time, hashlib
from pathlib import Path
import numpy as np
import legophys
pile = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
p = json.loads((pile / 'pile.json').read_text()); pieces = pile.parent / 'pieces'
w = None
for r, q in zip(p['plan'], p['final_poses_xyzwxyz']):
    t = (pieces / f"{r['part_id']}.json").read_text()
    if w is None: w = legophys.World.from_catalog_part(t, xyz=q[:3], wxyz=q[3:])
    else: w.add_catalog_part(t, q[:3], q[3:])
w.step(round(.5 / w.dt))
nat = legophys._native
st = getattr(nat, 'stage_seconds', None); sc = getattr(nat, 'solver_counters', None)
s0 = st() if st else None; c0 = sc() if sc else None
P0 = np.asarray(w.poses())[:, :3]; path = np.zeros(len(P0)); prev = P0
t0 = time.perf_counter()
for _ in range(N // 10):
    w.step(10); P = np.asarray(w.poses())[:, :3]; path += np.linalg.norm(P - prev, axis=1); prev = P
dt = time.perf_counter() - t0
out = {'native': hashlib.sha256(Path(nat.__file__).read_bytes()).hexdigest()[:16], 'bodies': len(p['plan']), 'ms_per_tick': dt / N * 1e3,
       'max_path_mm': float(path.max() * 1e3), 'bodies_path_gt_0.1mm': int((path > 1e-4).sum())}
if st:
    s1 = st(); out.update({k: (s1[i] - s0[i]) / N * 1e3 for i, k in enumerate(('collide_ms', 'solve_ms', 'scene_ms'))})
if sc:
    c1 = sc(); d = {k: c1[k] - c0.get(k, 0) for k in c1}
    if d.get('catalog_solves'): d['sweeps_per_solve'] = d['catalog_sweeps'] / d['catalog_solves']
    out['counters'] = d
print(json.dumps(out))
