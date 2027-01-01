"""drag_after.py   My place lessons in which the leaving hand still moves the piece: turn and shift of the told piece between the start of the retract and the end. Read only; prints over 10 degrees or 5 mm."""
import json
from pathlib import Path

import numpy as np

from so101 import arm_planner as planner

L = Path('/mnt/data/lego-planner-takeover/loop')
gone = {json.loads(line).get('trajectory') for line in (L / 'withdrawn-held.jsonl').read_text().splitlines()}
turns, found = [], []
for row in map(json.loads, (L / 'answered-held.jsonl').read_text().splitlines()):
    if row['command'] != 'place' or row['trajectory'] in gone:
        continue
    folder = L / 'answered/trajectories' / row['trajectory']
    i = json.loads((folder / 'trajectory.json').read_text())['command']['target_index']
    with np.load(folder / 'motion.npz') as m:
        phases, times, poses = m['tick_phase'].astype(str), m['time_s'], m['body_poses_xyz_wxyz'][:, i].astype(float)
    at = np.flatnonzero(phases == 'retract')
    if not len(at):
        print('no retract', row['trajectory'])
        continue
    k = min(int(np.searchsorted(times, at[0] * .002)), len(poses) - 1)
    turn = np.degrees(np.arccos(np.clip((np.trace(planner.rotation(poses[k, 3:]).T @ planner.rotation(poses[-1, 3:])) - 1) / 2, -1, 1)))
    shift = np.linalg.norm(poses[-1, :3] - poses[k, :3]) * 1e3
    turns.append(turn)
    if turn > 10 or shift > 5:
        found.append((round(turn), round(shift, 1), row['trajectory'], row.get('source'), row['kind']))
print(len(turns), 'places; turn after the hand begins to leave, 50/90/99/100 %', np.percentile(turns, [50, 90, 99, 100]).round(1))
print(len(found), *sorted(found, reverse=True), sep='\n')
