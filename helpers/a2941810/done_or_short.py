"""Of the pushes drawn a step: is the piece at the goal, and where is the hand? The two kinds that must balance are 'gone, done' and 'gone, short by 8-25 mm' (coordinator, Dec 30: come back only if the distance says so).
usage: PUSH_SHARE=.33 HOMEWARD=.25 NEWEST=.8 UPRIGHT=.75 done_or_short.py rlN [STEPS=60]        CPU"""
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
from so101.trajectory_data import load_trajectory
import draws
from push_panel import hand

C, steps = Path(os.environ['LEGO_ROOT']) / f'data/corrections/round-{sys.argv[1]}', int(sys.argv[2]) if len(sys.argv) > 2 else 60
s = Snapshot(C / 'sft')
E, R = s.view.report['corrections'], s.view.report['recordings']
known = {}


def kind(name, frame):
    if (name, frame) not in known:
        t = load_trajectory(C / 'trajectories' / name)
        piece = np.asarray(t['body_poses_xyz_wxyz'][frame])[t.command['target_index'], :3]
        left = 1000 * np.linalg.norm(piece[:2] - np.asarray(t.command['goal_xy'], float))
        far = 100 * np.linalg.norm(hand(np.asarray(t['joint_positions_rad'][frame])) - piece)
        known[name, frame] = ('gone (12+ cm)' if far >= 12 else 'off (5-12 cm)' if far >= 5 else 'at the piece') + ', ' + ('done' if left <= 8 else 'short 8-25 mm' if left <= 25 else 'further to go')
    return known[name, frame]


for homeward in (os.environ.get('HOMEWARD', '1'), *os.environ.get('ALSO', '').split()):
    os.environ['HOMEWARD'] = homeward
    draw = draws.Draw(CorrectionWindows(s, 2, .5, 2, None, 0, float(os.environ.get('NEWEST', .7)), None, None).draw, s, 2, float(os.environ.get('UPRIGHT', 1)))
    found, grasps = Counter(), Counter()
    for _ in range(steps):
        for key in draw(32):
            rid = s.segments[s.data[key][2]][0]['recording_id']
            if R[rid]['command'] == 'grasp':
                grasps['tilted' if draw.tilted(rid) else 'upright, only on the way down' if draw.only_down(key, rid) else 'upright, others (closing among them)'] += 1
            if R[rid]['command'] == 'push':
                found[kind(R[rid]['trajectory'], int(key.rsplit(':', 1)[1]))] += 1
    print(f'HOMEWARD {homeward}: pushes {sum(found.values()) / steps:.1f} of 32 a step |', {k: round(v / steps, 2) for k, v in sorted(found.items())}, '| grasps', {k: round(v / steps, 2) for k, v in sorted(grasps.items())}, '| gave way', round(draw.tally['grasps on the way down that gave way'] / steps, 2), flush=True)
