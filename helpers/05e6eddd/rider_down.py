"""rider_down.py   Place lessons of mine in the loop's list in which another piece comes down at the goal together with the told one: from the told piece's highest moment on it goes the same way within 30 mm and ends over 15 mm lower. Same rule as loop_one.py check. Read only."""
import json
from pathlib import Path

import numpy as np

L = Path('/mnt/data/lego-planner-takeover/loop')
gone = {json.loads(line).get('trajectory') for line in (L / 'withdrawn-held.jsonl').read_text().splitlines()}
looked, found = 0, 0
for row in map(json.loads, (L / 'answered-held.jsonl').read_text().splitlines()):
    if row['command'] != 'place' or row['trajectory'] in gone:
        continue
    folder = L / 'answered/trajectories' / row['trajectory']
    doc = json.loads((folder / 'trajectory.json').read_text())
    i = doc['command']['target_index']
    with np.load(folder / 'motion.npz') as m:
        start = int(np.searchsorted(m['time_s'], doc['correction']['decision_tick'] * .002 - 1e-6))
        ways = m['body_poses_xyz_wxyz'][start:, :, :3].astype(float)
    ways = ways[int(ways[:, i, 2].argmax()):]
    ways = ways - ways[0]
    down = -ways[-1][:, 2]
    apart = np.linalg.norm(ways - ways[:, [i]], axis=2).max(0)
    along = (apart < .03) & (down > .015)
    along[i] = False
    looked += 1
    if down[i] > .015 and along.any():
        found += 1
        print(row['trajectory'], row.get('source'), row['kind'], 'told down', round(down[i] * 1e3), 'mm;', [(int(k), 'down', round(down[k] * 1e3), 'apart', round(apart[k] * 1e3)) for k in np.flatnonzero(along)][:5])
print(looked, 'places looked at,', found, 'set another piece down with the told one')
