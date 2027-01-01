"""Of the pushes that the lessons draw (corrections, 200 steps, with the draw of the lessons): how many windows begin on the way home, how far the hand is from the piece and the piece from its goal then. usage: push_home.py rlN"""
import os
from pathlib import Path
import sys
from collections import Counter

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.corrections import CorrectionWindows
from so101.control_model.rolling_resident import Snapshot
from so101.trajectory_data import load_trajectory
import draws

C = Path(os.environ['LEGO_ROOT']) / f'data/corrections/round-{sys.argv[1]}'
s = Snapshot(C / 'sft')
E, R = s.view.report['corrections'], s.view.report['recordings']
draw = draws.Draw(CorrectionWindows(s, 2, .5, 2, None, 0, .8, None, None).draw, s, 2, .75)
found, known, first = [], {}, True
for i in range(200):
    for k in draw(32):
        rid = s.segments[s.data[k][2]][0]['recording_id']
        if R[rid]['command'] != 'push':
            continue
        if rid not in known:
            known[rid] = load_trajectory(C / 'trajectories' / R[rid]['trajectory'])
        t = known[rid]
        if first:
            first = False
            print('arrays', {name: np.asarray(t[name]).shape for name in t.arrays} if hasattr(t, 'arrays') else [x for x in dir(t) if not x.startswith('_')], t.command, flush=True)
            if len(sys.argv) > 2:
                raise SystemExit
        frame = int(k.rsplit(':', 1)[1])
        tick = int(t.observation_ticks[frame])
        phases = t['tick_phase']
        piece = np.asarray(t['body_poses_xyz_wxyz'][frame])[t.command['target_index'], :2]
        found.append((str(phases[min(tick, len(phases) - 1)]), 1000 * float(np.linalg.norm(piece - np.asarray(t.command['goal_xy'], float))), str(E[rid].get('newest') or 'older')))
n = len(found)
print(n, 'push windows in 200 steps |', {p: f'{c / n:.1%}' for p, c in Counter(p for p, _, _ in found).most_common()})
for name in ('retract', 'rest'):
    off = [d for p, d, _ in found if p == name]
    if off:
        print(name, len(off), 'piece from goal mm, 10/50/90%', np.percentile(off, [10, 50, 90]).round(1), '| over 8 mm', sum(d > 8 for d in off), Counter(w for p, _, w in found if p == name).most_common())
