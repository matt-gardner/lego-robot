"""How long the hand stands still at the piece before its jaws begin to close, in recordings. usage: waits.py DATA [--each 80]

Standing: from when the hand is within 1.5 mm and 1.5 degrees of where it is once the jaws have closed by .03 rad, until then. Sources: whole recordings and corrections of closed sets, the correction's own part only (after decision_tick).
Also the time from closing begun (.03 rad) to the first tick of the lift phase.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import new_starts  # First: sets thread counts before numpy.
import numpy as np

from so101 import grasp_continuation as grasping

DT = .002
parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('--each', type=int, default=80)
parser.add_argument('--more', type=Path, nargs='*', default=[], help='folders with trajectories/')
args = parser.parse_args()
arm, rng, E = new_starts.begin(args.data), np.random.default_rng(1), args.data.parent
groups = defaultdict(list)
for path in rng.permutation(sorted(map(str, (args.data / 'trajectories').glob('*/traj_*'))))[:1500]:
    groups['data/trajectories'].append(Path(path))
for path in rng.permutation(sorted(map(str, (E / 'results').glob('*/CLOSED')))):
    name = Path(path).parent.name
    rows = Path(path).parent / 'rows.jsonl'
    if rows.exists():
        used = set((Path(path).parent / 'use.txt').read_text().split())
        groups[''.join(c for c in name.split('batch')[0].split('round')[0] if not c.isdigit()).strip('-')] += [Path(row['folder']) for row in map(json.loads, rows.read_text().splitlines()) if row.get('id') in used and 'folder' in row]
for folder in args.more:
    groups[str(folder)] += [path.parent for path in folder.glob('trajectories/*/*/trajectory.json')]
for name, folders in groups.items():
    stands, held, shares = [], [], []
    for k in rng.permutation(len(folders)):
        if len(stands) >= args.each:
            break
        folder = folders[k]
        if not (folder / 'motion.npz').exists():
            continue
        doc = json.loads((folder / 'trajectory.json').read_text())
        if doc['command']['phrase'] not in ('grasp', 'place') or not doc['success']:
            continue
        with np.load(folder / 'motion.npz') as file:
            joints, phases = file['tick_joint_positions_rad'].astype(float), file['tick_phase'].astype(str)
        first = (doc.get('correction') or {}).get('decision_tick', 0)
        closes = np.flatnonzero(phases[first:] == 'close')
        if not len(closes):
            continue
        close = first + int(closes[0])
        shut = close + int(np.argmax(joints[close:, 5] < joints[close, 5] - .03))
        site, tick = arm.site(joints[shut]), shut
        while tick > first:
            at = arm.site(joints[tick - 5 if tick - 5 > first else first])
            if np.linalg.norm(at[:3] - site[:3]) > .0015 or grasping.turn_between(at[3:], site[3:]) > np.radians(1.5):
                break
            tick = max(first, tick - 5)
        stands.append((shut - tick) * DT)
        lifts = np.flatnonzero(phases[shut:] == 'lift')
        if len(lifts):
            still = np.flatnonzero(joints[shut:shut + lifts[0], 5] > joints[shut + lifts[0], 5] + .02)
            held.append((lifts[0] - (still[-1] if len(still) else 0)) * DT)
    if len(stands) >= 5:
        q = lambda values: np.percentile(values, [10, 50, 90]).round(2).tolist() if values else '-'
        print(f'{name:32s} n {len(stands):3d}  stands before closing {q(stands)} s, over .5 s: {np.mean(np.array(stands) > .5):.0%}; jaws still before the lift {q(held)} s', flush=True)
