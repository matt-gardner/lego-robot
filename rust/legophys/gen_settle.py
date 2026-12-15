"""Run fasttests generation.generate(seed, 30, settle) with the wheel on PYTHONPATH; report
the worst-moving bodies in the final 1 s from the recording (kept dir printed).
usage: gen_settle.py SEED SETTLE"""
import sys, glob, os
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import generation, json
import numpy as np
r = generation.generate(int(sys.argv[1]), 30, float(sys.argv[2]))
print(json.dumps({k: r.get(k) for k in ('passed', 'checks', 'deepest_overlap_mm', 'simulated_s', 'hard_motion', 'error')}))
for d in glob.glob(os.path.join(r.get('dir', ''), '*_0001')):
    z = np.load(os.path.join(d, 'generation-poses.npz')); P, T = z['poses_xyzwxyz'], z['time_s']; ids = z['part_ids']
    i1 = np.searchsorted(T, T[-1] - 1.0)
    path = np.nansum(np.linalg.norm(np.diff(P[i1:, :, :3], axis=0), axis=2), axis=0)
    net = np.linalg.norm(P[-1, :, :3] - P[i1, :, :3], axis=1)
    for j in np.argsort(-path)[:4]:
        print('  body', j + 1, ids[j], 'path_1s_mm', round(float(path[j]) * 1e3, 3), 'net_mm', round(float(net[j]) * 1e3, 3))
print('dir', r.get('dir'))
