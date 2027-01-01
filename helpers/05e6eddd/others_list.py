"""others_list.py   My lessons in the loop's list in which another piece ends over 80 mm from where it lay at the start of the answer. Read only."""
import json
from pathlib import Path
import numpy as np
L = Path('/mnt/data/lego-planner-takeover/loop'); gone = {json.loads(l).get('trajectory') for l in (L / 'withdrawn-held.jsonl').read_text().splitlines()}; n = 0
for r in map(json.loads, (L / 'answered-held.jsonl').read_text().splitlines()):
    if r['trajectory'] in gone: continue
    f = L / 'answered/trajectories' / r['trajectory']; d = json.loads((f / 'trajectory.json').read_text()); i = d['command']['target_index']
    with np.load(f / 'motion.npz') as m: P = m['body_poses_xyz_wxyz'][int(np.searchsorted(m['time_s'], d['correction']['decision_tick'] * .002 - 1e-6)):, :, :3].astype(float)
    way = np.linalg.norm(P[-1] - P[0], axis=1) * 1e3; way[i] = 0; n += 1
    if way.max() > 80: k = int(way.argmax()); print(round(way[k]), 'mm, rose', round((P[:, k, 2] - P[0, k, 2]).max() * 1e3), r['trajectory'], r['command'], r.get('set') or 'play', r['kind'])
print(n, 'looked at')
