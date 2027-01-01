"""Do the hands that hesitate wait, or are they stuck? For the 22 whole grasps: from the arrival (40 mm) until the jaws first close, how far the ordered hand lies below the real one, and whether a finger touches something. After 21f1f7ff's finding of Dec 30. usage: stuck.py SET ..."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

ROOT = Path(os.environ['LEGO_ROOT']) / 'data/trajectories'
for name in sys.argv[1:]:
    seen = {True: Counter(), False: Counter()}
    for row in map(json.loads, (W / 'validation' / name / 'attempts.jsonl').read_text().splitlines()):
        if row['kind'] != 'grasp whole':
            continue
        t = load_trajectory(ROOT / row['trajectory'])
        robot, dt = robot_of(t), t.doc['control_dt_s']
        m = np.load(W / 'validation' / name / 'motion' / f"{row['attempt']}.npz")
        close = int(np.flatnonzero(np.asarray(t['tick_phase']).astype(str) == 'close')[0])
        spot = robot.hand(t['tick_joint_positions_rad'][close])
        q, asked, start = m['tick_joint_positions_rad'], m['requested_joint_targets_rad'], int(row['outcome']['late_start']['tick'])
        ks = np.arange(start, len(asked), 25)
        real, told = (np.array([robot.hand(x[k]) for k in ks]) * 1e3 for x in (q, asked))
        off = real - spot * 1e3
        near = (np.linalg.norm(off[:, :2], axis=1) < 40) & (off[:, 2] < 60)
        if not near.any():
            seen[bool(row['success'])]['never near'] += 1
            continue
        a = int(np.argmax(near))
        jaw = asked[ks[a:], 5]
        shut = np.flatnonzero(jaw < np.maximum.accumulate(jaw) - .15)
        end = a + (int(shut[0]) if len(shut) else len(jaw))
        still = np.linalg.norm(np.diff(real[a:end + 1], axis=0), axis=1) / (25 * dt) < 20 if end > a + 1 else np.zeros(0, bool)  # Slower than 20 mm/s.
        long = still.sum() * 25 * dt
        lower = (real - told)[a:end, 2][:len(still)][still]
        touch = [(int(k), bool(found)) for k, found in row['outcome']['touches']['rows']]
        touching = [next((on for k, on in reversed(touch) if k <= ks[a + i]), False) for i in np.flatnonzero(still)]
        kind = 'under 2 s' if long < 2 else 'STUCK' if np.median(lower) > 5 and np.mean(touching) > .5 else 'waits free' if np.mean(touching) < .5 else 'touches, no pressing'
        seen[bool(row['success'])][kind] += 1
        if not row['success']:
            print(f"  {name:22} {row['start'][:9]} {row['seed']:4} stands {long:.1f} s before closing | order below the hand {np.median(lower) if len(lower) else float('nan'):.0f} mm | touches {np.mean(touching) if touching else 0:.0%} | {kind}{'' if len(shut) else ', never closes'}")
    print('==', name, 'failed', dict(seen[False]), '| succeeded', dict(seen[True]))
