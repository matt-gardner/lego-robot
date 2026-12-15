"""Per-tick cost of a settled catalog pile, sleeping off vs on (same build).
Loads final poses (zero velocity), warms 0.5 s, then times N ticks in 50-tick
chunks; reports ms/tick, sleeping body count and max pose drift vs no-sleep.
usage: bench_sleep.py PILE_DIR [N]"""
import json, sys, time, hashlib
from pathlib import Path
import numpy as np
import legophys
pile = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
p = json.loads((pile / 'pile.json').read_text()); pieces = pile.parent / 'pieces'
def build(sleep):
    w = None
    for r, q in zip(p['plan'], p['final_poses_xyzwxyz']):
        t = (pieces / f"{r['part_id']}.json").read_text()
        if w is None: w = legophys.World.from_catalog_part(t, xyz=q[:3], wxyz=q[3:])
        else: w.add_catalog_part(t, q[:3], q[3:])
    if sleep: w.configure_sleeping(True)
    return w
out = {'native': hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest()[:16], 'bodies': len(p['plan'])}
poses = {}
for sleep in (False, True):
    w = build(sleep); w.step(round(.5 / w.dt))
    times = []; asleep = []
    s0 = legophys._native.stage_seconds()
    for _ in range(N // 50):
        t0 = time.perf_counter(); w.step(50); times.append((time.perf_counter() - t0) / 50 * 1e3)
        asleep.append(w.sleeping_bodies() if sleep else 0)
    s1 = legophys._native.stage_seconds()
    stage = {k: (s1[i] - s0[i]) / N * 1e3 for i, k in enumerate(('collide_ms', 'solve_ms', 'scene_ms'))}
    poses[sleep] = np.asarray(w.poses())
    out['sleep' if sleep else 'nosleep'] = {'ms_per_tick_mean': float(np.mean(times)), 'ms_per_tick_last200': float(np.mean(times[-4:])),
                                            'sleeping_bodies_end': asleep[-1], 'sleeping_max': max(asleep), **stage}
out['max_pose_diff_m'] = float(np.abs(poses[True][:, :3] - poses[False][:, :3]).max())
print(json.dumps(out))
