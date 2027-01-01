"""Mean or medoid of several draws? The rule, written on Dec 26 at 05:47 before any number was seen: from 16 draws of 670 at each late start of the 106, after 0.5 s (what is carried out).
A state is two-peaked if its draws fall into two groups (best split along the strongest direction of place and turn, 1 degree counted as 0.5 mm) of at least 3 each, whose middles are more than
4 pooled standard deviations apart (chance splits of one normal heap give about 2.7) and more than 5 mm or 15 degrees. Over 10% two-peaked states: medoid. Otherwise: mean.   CPU only."""
import json
import os
from pathlib import Path
import sys

sys.path[:0] = ['/Users/matt/lego-robot-next/src']
import numpy as np

from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
arm = np.load(W / 'turn-split-joints.npz')['s670']
test = np.load(W / 'turn-split.npz')['test']
robot = robot_of(load_trajectory(ROOT / 'data/trajectories' / json.loads(open(W / 'validation/r2-old/attempts.jsonl').readline())['trajectory']))


def split(x):
    x = x - x.mean(0)
    line = np.sort(x @ np.linalg.svd(x, full_matrices=False)[2][0])
    best = (0., 0.)
    for cut in range(3, len(line) - 2):
        a, b = line[:cut], line[cut:]
        within = np.sqrt((((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / (len(line) - 2))
        best = max(best, ((b.mean() - a.mean()) / max(within, 1e-9), b.mean() - a.mean()))
    return best


for k, name in enumerate(('0.5 s', '1 s', '1.67 s')):
    for label, own in (('late starts of the 106', test), ('corrections that only judge', ~test)):
        found, scatter = [], []
        for state in arm[own]:
            hand = np.array([robot.hand(q[k]) for q in state]) * 1e3
            found.append(split(np.c_[hand, np.degrees(state[:, k, 4]) * .5]))
            scatter.append(hand.std(0, ddof=1))
        found, chance = np.array(found), np.array([split(np.random.default_rng(i).normal(size=(16, 4)) * [2, 2, 2, 2])[0] for i in range(2000)])
        two = (found[:, 0] > 4) & (found[:, 1] > 5)
        print(f'{name:6} {label:28} two-peaked {two.sum()} of {len(two)} ({two.mean():.0%}) | one heap would give {np.mean(chance > 4):.1%} | scatter of the draws x/y/z mm {np.sqrt((np.array(scatter) ** 2).mean(0)).round(1).tolist()}')
        if k == 0 and own is test:
            print('   the rule says:', 'medoid' if two.mean() > .1 else 'mean')
            (W / 'plans-as').write_text('medoid' if two.mean() > .1 else 'mean')
