"""Which bodies leave the table region in a generation pile, and when.
usage: gen_offtable.py SEED [SETTLE] (wheel on PYTHONPATH)"""
import sys, glob, os, json
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import generation
import numpy as np
r = generation.generate(int(sys.argv[1]), 30, float(sys.argv[2]) if len(sys.argv) > 2 else 10.0)
print(json.dumps({k: r.get(k) for k in ('passed', 'checks', 'simulated_s', 'hard_motion')}))
for d in glob.glob(os.path.join(r.get('dir', ''), '*_0001')):
    z = np.load(os.path.join(d, 'generation-poses.npz'))
    P, T, ids = z['poses_xyzwxyz'], z['time_s'], z['part_ids']
    r_xy = np.linalg.norm(P[:, :, :2], axis=2)
    far = np.argsort(-np.nanmax(r_xy, axis=0))[:3]
    for j in far:
        speed = np.linalg.norm(np.diff(P[:, j, :3], axis=0), axis=1) / np.diff(T)
        k = int(np.nanargmax(speed))
        print('body', j + 1, ids[j], 'max r_xy mm', round(float(np.nanmax(r_xy[:, j])) * 1e3, 1), 'final xyz mm',
              np.round(P[-1, j, :3] * 1e3, 1).tolist(), 'peak speed m/s', round(float(speed[k]), 3), 'at t', round(float(T[k + 1]), 3))
print('dir', r.get('dir'))
