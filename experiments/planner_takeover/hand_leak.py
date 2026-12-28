"""What the arm alone tells about the turn that is needed, in scenes with a rolled hand. usage: hand_leak.py SCENES.json

joint     correlation of the wrist roll at the decision with the needed turn, over all recordings; its square is the share of the turn's spread that the joint explains without any picture
all five  the same for a straight-line guess from the five arm joints, each scene guessed from the others
history   movement of the wrist roll over the three camera frames before the decision, degrees
"""
import json
from pathlib import Path
import sys

import numpy as np

rows = []
for scene in json.loads(Path(sys.argv[1]).read_text())['scenes']:
    for entry in scene['recordings']:
        if entry['turned'] != 'hand':
            continue
        begin = json.loads((Path(entry['folder']) / 'trajectory.json').read_text())['correction']['decision_tick']
        with np.load(Path(entry['folder']) / 'motion.npz') as motion:
            joints = np.degrees(motion['tick_joint_positions_rad'][[begin - 50, begin]].astype(float))
        rows.append((scene['scene'], entry['stay'], entry['need_deg'], joints[1][:5], np.abs(joints[1][4] - joints[0][4]), np.abs(joints[1][:4] - joints[0][:4]).max()))
names, stay, need, arm, moved, other = [np.array(column) for column in zip(*rows)]
print(len(rows), 'recordings of', len(set(names)), 'scenes; joint', round(float(np.corrcoef(arm[:, 4], need)[0, 1]), 2), '; roll of stay hands 10/50/90%', np.percentile(arm[stay, 4], [10, 50, 90]).round(), 'of turn hands', np.percentile(arm[~stay, 4], [10, 50, 90]).round())
guess = np.zeros(len(rows))
for name in set(names):
    out = names == name
    fit = np.linalg.lstsq(np.c_[arm[~out], np.ones((~out).sum())], need[~out], rcond=None)[0]
    guess[out] = np.c_[arm[out], np.ones(out.sum())] @ fit
print('all five, guessed from other scenes: explains', round(float(1 - ((need - guess) ** 2).sum() / ((need - need.mean()) ** 2).sum()), 2), 'of the spread')
print('turns to the left', round(float((need[~stay] > 0).mean()), 2), '; history: roll moved, stay 50/90%', np.percentile(moved[stay], [50, 90]).round(2), 'turn', np.percentile(moved[~stay], [50, 90]).round(2), '; other joints, stay', np.percentile(other[stay], [50, 90]).round(2), 'turn', np.percentile(other[~stay], [50, 90]).round(2))
