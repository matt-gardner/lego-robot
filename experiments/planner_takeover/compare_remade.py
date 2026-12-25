"""Old and new recordings of the same states: when closing begins, by distance. usage: compare_remade.py DATA OLD_SET NEW_OUT"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

import compare_motion

data, old_set, out = map(Path, sys.argv[1:4])
compare_motion.begin(str(data / 'robot' / compare_motion.ROBOT_FILE))
site = compare_motion.ROBOT.site
old = {p.name: p for p in (old_set / 'trajectories').glob('*/traj_*')}
new = {p.name: p for p in (out / 'trajectories').glob('*/traj_*')}
found = {}
for path in (out / 'states').glob('*.json'):
    found.update(json.loads(path.read_text()))


def facts(folder):
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz') as file:
        q, phase = file['tick_joint_positions_rad'], file['tick_phase']
    tick = doc['correction']['decision_tick']
    close = np.flatnonzero(phase == 'close')
    close = int(close[close >= tick][0])
    hand, at = site(q[tick]), site(q[close])
    return dict(kind=doc['correction']['kind'], away=np.linalg.norm(hand[:3] - at[:3]) * 1e3, turn=np.degrees(2 * np.arccos(min(1., abs(hand[3:] @ at[3:])))), jaw=np.degrees(q[close, 5] - q[tick, 5]), wait=(close - tick) * .002)


print(Counter(next(iter(row)) for row in found.values()), Counter(row.get('none') or row.get('kept') for row in found.values() if 'new' not in row))
pairs = [(facts(old[name]), facts(new[row['new']])) for name, row in found.items() if 'new' in row]
print('kinds old -> new', Counter((a['kind'], b['kind']) for a, b in pairs))
print('distance of the new grasp; seconds until closing begins, 25/50/75%, old and new; closing within 1 s')
for low, high in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 80)):
    some = [(a, b) for a, b in pairs if low <= b['away'] < high]
    if some:
        old_wait, new_wait = np.array([(a['wait'], b['wait']) for a, b in some]).T
        print(f'{low}-{high} mm n={len(some)}: old {np.percentile(old_wait, [25, 50, 75]).round(2)} new {np.percentile(new_wait, [25, 50, 75]).round(2)}; within 1 s {np.mean(old_wait <= 1):.0%} -> {np.mean(new_wait <= 1):.0%}; turn {np.median([b["turn"] for _, b in some]):.0f} deg, jaw change {np.median([abs(b["jaw"]) for _, b in some]):.0f} deg')
