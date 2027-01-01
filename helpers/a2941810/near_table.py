"""Grasp windows per step that begin with the hand already at the piece (within 15 mm beside and 15 mm above where it closes, jaws not closing yet), split by the roll still to go. Winner against RUN, as the trainer draws them.
usage: near_table.py RUN      files only, one process. The closing pose of the recording stands for the nearest grasp."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT, STEPS = Path(os.environ['LEGO_ROOT']), 450
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

paths = {}
for run in ('clean-corrections', sys.argv[1]):
    argv = json.loads((ROOT / 'outputs' / run / 'prepared.json').read_text())['argv']
    at = lambda flag: len(argv) - 1 - argv[::-1].index(flag)
    last = lambda flag, kind=str, other=None: kind(argv[at(flag) + 1]) if flag in argv else other
    store = Path(last('--corrections'))
    snap, about = Snapshot(store), json.loads(Path(argv[at('--blind-grasps') + 1]).read_text())
    rows, entries, instead = snap.view.report['recordings'], snap.view.report['corrections'], last('--corrections-instead', json.loads)
    own = set(instead['swap']['sets']) if instead else set()
    windows = CorrectionWindows(snap, last('--seed', int), last('--corrections-at-decision', float), last('--corrections-groups', int), last('--corrections-closing', float), last('--corrections-turned', int), last('--corrections-newest', float), last('--corrections-reserved'), instead)
    if not instead:  # Compare the same stretch of the draw.
        for _ in range(450):
            windows.draw(16)
    count, new = Counter(), Counter()
    for _ in range(STEPS):
        for key in windows.draw(16):
            rid, frame = snap.segments[snap.data[key][2]][0]['recording_id'], int(key.rsplit(':', 1)[1])
            if windows.command[key] != 'grasp' or about[rid]['closes'] is None:
                continue
            if rid not in paths:
                t = load_trajectory(store.parent / 'trajectories' / rows[rid]['trajectory'])
                robot, q = robot_of(t), np.asarray(t['joint_positions_rad'])
                paths[rid] = np.array([robot.hand(x) for x in q]), np.degrees(q[:, 4])
            hand, roll = paths[rid]
            closes = min(about[rid]['closes'], len(hand) - 1)
            if frame > closes - 3:
                kind = 'closing or held'
            else:
                gap = hand[frame] - hand[closes]
                near = np.linalg.norm(gap[:2]) <= .015 and gap[2] <= .015
                left = abs(roll[closes] - roll[frame])
                ring = not near and np.linalg.norm(gap[:2]) <= .04 and gap[2] <= .04
                kind = ('ring to 40 mm, ' + ('up to 15' if left <= 15 else '15 to 45' if left <= 45 else 'over 45') if ring else 'far') if not near else 'near, up to 5 deg' if left <= 5 else 'near, 5 to 15' if left <= 15 else 'near, over 15'
            count[kind] += 1
            new[kind] += entries[rid].get('newest') in own
    near = sum(v for k, v in count.items() if k.startswith('near'))
    print(run, {k: f'{v / STEPS:.2f}' + (f' (new {new[k] / STEPS:.2f})' if own else '') for k, v in sorted(count.items())}, '| near:', round(near / STEPS, 2), 'a step, of it over 15 deg', f"{100 * count['near, over 15'] / near:.0f}%", 'up to 5 deg', f"{100 * count['near, up to 5 deg'] / near:.0f}%")
    if own:
        part = sum(v for k, v in new.items() if k.startswith('near'))
        print('   of the new ones that begin near:', {k: f'{100 * v / part:.0f}%' for k, v in sorted(new.items()) if k.startswith('near')})
