"""The new weights' grasps from rest taken together, and how much turning the correction sets hold.

usage: turned_summary.py FOLDER_WITH_TURNED_FILES [SET ...]
"""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

from planner_takeover import EVERY  # First: sets thread counts before numpy.
from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from turned_near_piece import between, closing_way

DATA, ROOT = Path('/mnt/dockyard/lego-robot-data/data'), Path('/mnt/data/lego-planner-takeover')
RIGHT, CLOSE = 15, 8


def from_rest(folder):
    rows, weights = [], Counter()
    for name in ('attempts-4', 'attempts-5', 'EVALUATION-ONLY-grasps-new', 'EVALUATION-ONLY-old-test-grasps-new'):
        attempts = {row['attempt']: row for row in map(json.loads, (ROOT / name / 'attempts.jsonl').read_text().splitlines())}
        for row in json.loads((folder / f'{name}.json').read_text()):
            attempt = next(a for key, a in attempts.items() if row['name'].endswith(key))
            if 'whole' not in attempt['kind'] and 'rest' not in attempt['kind']:
                continue
            weights[attempt['weights']['name']] += 1
            near = []
            for look in row['looks']:
                if not look['open'] and near:
                    break
                if look['open'] and 'turn' in look:
                    near.append(look)
            if near:
                rows.append(dict(first=near[0], last=near[-1], success=row['success'], pile=row['pile'], stands=[look for look in near if look['stands']]))
    print('weights', dict(weights))
    return rows


def main():
    rows = from_rest(Path(sys.argv[1]))
    last = [row['last'] for row in rows]
    right = np.array([look['turn'] < RIGHT for look in last])
    close = np.array([look['flat_mm'] < CLOSE for look in last])
    won = np.array([bool(row['success']) for row in rows])
    # Fitting ways lie evenly spaced, so a mean of c degrees for a random hand means ways 4 c apart.
    chance = np.mean([min(1, 2 * RIGHT / (4 * look['chance'])) for look in last])
    print(f'{len(rows)} attempts from rest on {len({row["pile"] for row in rows})} piles that came within 40 mm; last look before closing:')
    print(f'  turned right (under {RIGHT} deg): {right.sum()}; at random it would be {chance * len(rows):.0f}')
    print(f'  middle turn {np.median([look["turn"] for look in last]):.0f} deg, a random hand {np.median([look["chance"] for look in last]):.0f}; at the first look {np.median([row["first"]["turn"] for row in rows]):.0f}')
    for words, mask in (('right and near', right & close), ('near, turned wrong', close & ~right), ('right, not near', right & ~close), ('neither', ~right & ~close)):
        print(f'  {words}: {mask.sum()}, succeeded {(won & mask).sum()}')
    change = np.array([row['last']['turn'] - row['first']['turn'] for row in rows])
    print(f'  while near the piece: better by over 10 deg {(change < -10).sum()}, worse {(change > 10).sum()}, about the same {(abs(change) <= 10).sum()}')
    demo_recorder.engine(wheels=DATA / 'engine')
    arm = planner.Arm(str(DATA / 'robot' / ROBOT))
    way = lambda q: closing_way(planner.rotation(np.asarray(arm.site(q))[3:]))
    for name in sys.argv[2:]:
        whole, half, near = [], [], []
        for path in sorted((ROOT / 'corrections' / name / 'trajectories').glob('*/*/trajectory.json')):
            entry = json.loads(path.read_text())['correction']
            with np.load(path.with_name('motion.npz'), allow_pickle=False) as file:
                joints, phases, times = file['joint_positions_rad'], file['phase'], file['time_s']
            start = int(np.searchsorted(times, entry['decision_tick'] * demo_recorder.DT - 1e-6))
            closing = np.flatnonzero(phases[start:] == 'close')
            if not len(closing):
                continue
            end = start + int(closing[0])
            a, b, c = way(joints[start]), way(joints[end]), way(joints[min(end, start + EVERY)])
            whole.append(math.degrees(between(a, b)))
            half.append(math.degrees(between(a, c)))
            near.append(np.linalg.norm(np.asarray(arm.site(joints[start]))[:3] - np.asarray(arm.site(joints[end]))[:3]) < .04)
        whole, half, near = map(np.array, (whole, half, near))
        print(f'{name}: {len(whole)} with a way to the grasp; turn from there to the grasp over 15 deg {np.mean(whole > 15):.0%}, over 30 {np.mean(whole > 30):.0%}')
        if near.any():
            some = near & (whole > 15)
            print(f'   beginning within 40 mm of the grasp: {near.sum()}, of these over 15 deg to turn {some.sum()}; share of that turn done in the first 0.5 s, middle {np.median(half[some] / whole[some]) if some.any() else math.nan:.0%}')


if __name__ == '__main__':
    main()
