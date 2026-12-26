"""Counts and shape of the answers of scripts/rest_stretch.py. usage: rest_stretch_table.py OUT"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import place_error  # First: sets thread counts before numpy.
import numpy as np

from so101 import arm_planner as planner
from turned_near_piece import between, closing_way

out, data = Path(sys.argv[1]), Path('/mnt/data/lego-planner-takeover/data')
place_error.begin(data)
arm = place_error.ARM
states = [json.loads(path.read_text()) for path in sorted((out / 'states').glob('*.json'))]
print(len(states), 'moments,', len(list((out / 'states').glob('*.failed'))), 'failed')
for band in ('near', 'far'):
    some = [state for state in states if state['job']['band'] == band]
    good = [({row['lie'] for row in state['rows'] if row['result'] == 'works'}, state) for state in some]
    whole = [(lies, state) for lies, state in good if 'right' in lies and len(lies) > 1]
    print(f"\n{band}: {len(some)} moments; scenes with 'right' and a turning lie {len(whole)}, answers {sum(len(lies) for lies, _ in whole)}, all three {sum(len(lies) == 3 for lies, _ in whole)}, piles {len({state['job']['name'].split('-')[0] for _, state in whole})}, attempts {len({state['job']['name'].rsplit('-', 1)[0] for _, state in whole})}; other answers {sum(len(lies) for lies, state in good) - sum(len(lies) for lies, _ in whole)}")
    for lie in ('as it was', 'right', 'opposite'):
        print(f'  {lie:<10}', dict(Counter(row['result'][:45] for state in some for row in state['rows'] if row['lie'] == lie).most_common(9)))
    print('  kinds', dict(Counter(row['kind'] for _, state in whole for row in state['rows'] if row['result'] == 'works')))
    # Does an answer come down only once it is turned and beside? The turn and the level way still to go when the hand is first within 10 mm of the height at which it closes.
    left, starts = [], []
    for _, state in whole:
        for row in state['rows']:
            if row['result'] != 'works':
                continue
            folder = Path(row['saved'])
            with np.load(folder / 'motion.npz', allow_pickle=False) as file:
                joints, phases, tick = file['tick_joint_positions_rad'], file['tick_phase'], json.loads((folder / 'trajectory.json').read_text())['correction']['decision_tick']
            close = tick + int(np.flatnonzero(phases[tick:] == 'close')[0])
            ticks = np.arange(tick, close + 1, 10)
            hands = np.array([arm.site(joints[t].astype(float)) for t in ticks])
            end = arm.site(joints[close].astype(float))
            way = closing_way(planner.rotation(end[3:]))
            high, level = hands[:, 2] - end[2], np.linalg.norm(hands[:, :2] - end[:2], axis=1) * 1e3
            low = int(np.argmax(high < .010))
            turn = np.degrees(between(closing_way(planner.rotation(hands[low, 3:])), way))
            left.append((row['lie'], turn, level[low], high[0] * 1e3 < 10))
            starts.append((row['lie'], np.degrees(between(closing_way(planner.rotation(hands[0, 3:])), way)), level[0], high[0] * 1e3, (close - tick) * .002))
    for lie in ('as it was', 'right', 'opposite'):
        s = np.array([row[1:] for row in starts if row[0] == lie], float)
        print(f'  {lie:<10} {len(s)}: to turn {np.percentile(s[:, 0], [5, 50, 95]).round(1).tolist()} deg, level way {np.percentile(s[:, 1], [5, 50, 95]).round().tolist()} mm, hand above the grasp {np.percentile(s[:, 2], [5, 50, 95]).round().tolist()} mm, closes after {np.percentile(s[:, 3], [5, 50, 95]).round(1).tolist()} s')
    high = [row for row in left if not row[3]]
    late = [row for row in high if row[1] > 10 or row[2] > 8]
    print(f'  begins over 10 mm above the grasp: {len(high)}; of these within 10 mm of its height with over 10 deg or 8 mm still to go: {len(late)} ({len(late) / max(1, len(high)):.0%}); begins low already: {len(left) - len(high)}')
