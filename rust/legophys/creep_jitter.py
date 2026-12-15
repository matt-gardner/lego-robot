"""Classify the last 1 s of each pile recording: worst body path vs net displacement.
jitter = path >> net (ratio > 3); creep = net ~ path. usage: creep_jitter.py RUN_DIR..."""
import sys, glob, os, collections
import numpy as np

for run in sys.argv[1:]:
    cls = collections.Counter()
    rows = []
    for f in sorted(glob.glob(os.path.join(run, 'seed*', '**', 'generation-poses.npz'), recursive=True)):
        z = np.load(f)
        P, T = z['poses_xyzwxyz'], z['time_s']
        i1 = np.searchsorted(T, T[-1] - 1.0)
        path = np.nansum(np.linalg.norm(np.diff(P[i1:, :, :3], axis=0), axis=2), axis=0) * 1e3
        net = np.linalg.norm(P[-1, :, :3] - P[i1, :, :3], axis=1) * 1e3
        j = int(np.nanargmax(path))
        if path[j] < 0.05:
            k = 'still'
        elif path[j] > 3 * max(net[j], 1e-9):
            k = 'jitter'
        else:
            k = 'creep'
        cls[k] += 1
        rows.append((f.split(os.sep)[-3] if 'seed' in f.split(os.sep)[-3] else f, k, round(float(path[j]), 3), round(float(net[j]), 3)))
    print(os.path.basename(run.rstrip('/')), dict(cls))
    for r in rows:
        if r[1] != 'still':
            print('  ', *r)
