"""Where the hands of made states really stand at the decision. usage: near_check.py DATA OUT_FOLDER STARTS.json"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

import compare_motion
from so101 import grasp_continuation as continuation

data, out, starts = Path(sys.argv[1]), Path(sys.argv[2]), {row['name']: row for row in json.loads(Path(sys.argv[3]).read_text())}
compare_motion.begin(str(data / 'robot' / compare_motion.ROBOT_FILE))
site, rows = compare_motion.ROBOT.site, defaultdict(list)
states = [state for path in (out / 'states').glob('*.json') for state in json.loads(path.read_text())]
print(len(states), 'states;', Counter(state.get('skipped') or ('own piece worked' if any(a['target'] == state['own'] and 'saved' in a for a in state['asked']) else 'own piece: ' + str(next(((a.get('left_out') or a['why']) for a in state['asked'] if a['target'] == state['own']), None))[:60]) for state in states).most_common(9))
print('groups', sum(sum('saved' in a for a in state.get('asked', ())) > 1 for state in states), 'errors', len(list((out / 'states').glob('*.failed'))))
for path in (out / 'all/trajectories').glob('*/traj_*/trajectory.json'):
    doc = json.loads(path.read_text())
    correction = doc['correction']
    if correction['same_state']['original_target'] != doc['command']['target_index']:
        continue
    with np.load(path.parent / 'motion.npz') as file:
        q, told, phase = file['tick_joint_positions_rad'], file['requested_joint_targets_rad'], file['tick_phase']
    with np.load(data / 'trajectories' / correction['recording'] / 'motion.npz') as file:
        recorded = site(file['tick_joint_positions_rad'][int(np.flatnonzero(file['tick_phase'] == 'close')[0])])
    tick = correction['decision_tick']
    hand, before, order, later = site(q[tick]), site(q[tick - 25]), site(told[tick - 1]), site(q[tick + 250])
    close = tick + int(np.flatnonzero(np.isin(phase[tick:], ('close', 'lift')))[0])
    end = site(q[close])
    rows[correction['made']].append((np.linalg.norm(hand[:2] - recorded[:2]) * 1e3, (hand[2] - recorded[2]) * 1e3, np.linalg.norm(hand[:3] - before[:3]) / .05 * 1e3, np.linalg.norm(order[:3] - hand[:3]) * 1e3, np.linalg.norm(hand[:3] - end[:3]) * 1e3,
                                     np.degrees(continuation.turn_between(hand[3:], end[3:])), np.linalg.norm(later[:3] - hand[:3]) * 1e3, (close - tick) * .002, np.degrees(q[tick, 5])))
names = 'beside the recorded grasp mm', 'above it mm', 'speed mm/s', 'order ahead mm', 'way to the new grasp mm', 'turn to it deg', 'moved in 0.5 s mm', 'closing after s', 'jaw deg'
for made, values in rows.items():
    print(f'\n{made}: {len(values)}')
    for name, column in zip(names, np.array(values).T):
        print(f'   {name:30s}', np.percentile(column, [5, 25, 50, 75, 95]).round(2).tolist())
