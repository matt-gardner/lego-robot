"""How high is the hand's ORDER at the first closing of 670's plan, against the recording's own order at its closing? First plans of the late starts of the 106 (held-out piles), as saved while playing. CPU only.
Closing: the jaw's order falls 3 degrees below its highest value so far. Heights at the grasp point, order against order."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

sys.path[:0] = ['/Users/matt/lego-robot-next/src']
import numpy as np

from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])


def closing(jaw):
    low = np.flatnonzero(np.degrees(np.maximum.accumulate(jaw) - jaw) >= 3)
    return int(low[0]) if len(low) else None


for name in sys.argv[1:]:
    rows, none = [], defaultdict(int)
    for r in map(json.loads, open(W / 'validation' / name / 'attempts.jsonl')):
        if r['kind'].endswith('whole'):
            continue
        t, z = load_trajectory(ROOT / 'data/trajectories' / r['trajectory']), np.load(W / 'validation' / name / 'decisions' / f"{r['attempt']}.npz")
        told, tick, robot = np.asarray(t['requested_joint_targets_rad'], float), r['outcome']['late_start']['tick'], robot_of(t)
        frames = told[np.minimum(tick + np.rint(np.arange(1, 121) / 30 / .002).astype(int) - 1, len(told) - 1)]  # Four seconds.
        plan, own = z['plan_rad'][0].astype(float), closing(frames[:, 5])
        k = closing(plan[:, 5])
        kind = 'beside' if 'beside' in r['kind'] else 'on the path'
        if own is None or k is None:
            none[kind, 'recording' if own is None else 'plan'] += 1
            continue
        goal, at = robot.hand(frames[own]) * 1e3, robot.hand(plan[k]) * 1e3
        rows.append(dict(kind=kind, pile=r['pile'], start=r['start'], high=at[2] - goal[2], level=float(np.linalg.norm(at[:2] - goal[:2])), sooner=(own - k) / 30, low=goal[2]))
    print(f'== {name}: {len(rows)} first plans with a closing; without one: {dict(none)}')
    rng = np.random.default_rng(0)
    for kind in ('on the path', 'beside'):
        for label, own in ((kind, [x for x in rows if x['kind'] == kind]), (f'{kind}, grip under 15 mm', [x for x in rows if x['kind'] == kind and x['low'] < 15])):
            piles = sorted({x['pile'] for x in own})
            if len(piles) < 5:
                print('  ', label, len(own), 'plans, too few piles')
                continue
            by = [np.array([[x['high'], x['high'] > 3, x['high'] < -3, x['level'], x['sooner']] for x in own if x['pile'] == p]).mean(0) for p in piles]
            again = np.array([np.mean([by[i] for i in rng.integers(len(by), size=len(by))], axis=0) for _ in range(4000)])
            mean, (low, high) = np.mean(by, axis=0), np.percentile(again, [2.5, 97.5], axis=0)
            print(f'   {label:32} {len(own):3} plans, {len(piles):2} piles | higher by {mean[0]:+.1f} mm [{low[0]:+.1f}, {high[0]:+.1f}] | over 3 mm too high {mean[1]:.0%} [{low[1]:.0%}, {high[1]:.0%}], too low {mean[2]:.0%} | level {mean[3]:.1f} mm | closes {mean[4]:+.2f} s sooner')
