"""swept.py LOW HIGH   Published places (not withdrawn) in which the lesson itself moves another piece by LOW to HIGH mm. Read only."""
import json
import sys
from pathlib import Path

import numpy as np

L = Path('/mnt/data/lego-planner-takeover/loop')
low, high = map(float, sys.argv[1:])
gone = {json.loads(line).get('trajectory') for line in (L / 'withdrawn-held.jsonl').read_text().splitlines()}
looked, found = 0, []
for row in map(json.loads, (L / 'answered-held.jsonl').read_text().splitlines()):
    folder = L / 'answered/trajectories' / row['trajectory']
    if row['command'] != 'place' or row['trajectory'] in gone or not folder.exists():
        continue
    doc, looked = json.loads((folder / 'trajectory.json').read_text()), looked + 1
    with np.load(folder / 'motion.npz') as m:
        k, P = int(np.searchsorted(m['time_s'], doc['correction']['decision_tick'] * .002 - 1e-6)), m['body_poses_xyz_wxyz']
        k = min(k, len(P) - 1)
        move = np.linalg.norm(P[-1, :, :3].astype(float) - P[k, :, :3], axis=1) * 1e3
    move[doc['command']['target_index']] = 0
    if low <= move.max() < high:
        found.append((round(float(move.max())), int(move.argmax()), row['trajectory'], row['source'], row['kind']))
print(looked, 'looked at;', len(found), f'move another piece by {low:.0f} to {high:.0f} mm')
for line in sorted(found, reverse=True)[:25]:
    print(*line)
