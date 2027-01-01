"""lift_time.py FOLDER ATTEMPT_END...   When the told piece first is 15 mm higher than at the start, and the play's length. Without names: median over all places, good and failed. Read only."""
import json
import sys
from pathlib import Path

import numpy as np

F, ok, bad = Path(sys.argv[1]), [], []
for r in map(json.loads, (F / 'attempts.jsonl').read_text().splitlines()):
    if r['command'] != 'place':
        continue
    with np.load(F / 'motion' / (r['attempt'] + '.npz')) as m:
        T, z = m['time_s'].astype(float), m['body_poses_xyz_wxyz'][:, r['target'], 2].astype(float)
    up = np.flatnonzero(z > z[0] + .015)
    last = next((k for k in range(len(z) - 1, 0, -1) if z[k] <= z[0] + .015), None)
    at = float(T[up[0]]) if len(up) else None
    if at is not None:
        (ok if r['success'] else bad).append(at)
    if r['attempt'].endswith(tuple(sys.argv[2:])) and sys.argv[2:]:
        print(r['attempt'][-6:], 'first 15 mm up at', at, 's; last time down at', round(float(T[last]), 1), 's of', round(float(T[-1]), 1))
print('first up, median: successes', np.median(ok).round(1), len(ok), '; failed', np.median(bad).round(1), len(bad))
