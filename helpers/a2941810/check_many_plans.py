"""Checks many_plans.py without the GPU: a stand-in policy and renderer, and the share of 670's own decisions on the 106 that count as near. usage: check_many_plans.py"""
import json
import os
from pathlib import Path
import sys

sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np

from many_plans import combine, several
from so101.trajectory_data import load_trajectory

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
F = W / 'validation/r2-old'


class Fake:
    normalization, sizes, batches, asked = dict(action_std=[1.] * 6), (4, 8), 0, []

    def decide(self, samples, seeds, noise_scale=0.):
        self.asked.append(len(seeds))
        return np.array([np.random.default_rng(seed).normal(size=(50, 6)) for seed in seeds]), None

    def ask(self, key, folder, look):
        pass


rng = np.random.default_rng(0)
draws = rng.normal(size=(8, 50, 6))
plan = combine(draws, np.ones(6), 16, 'mean')
assert np.allclose(plan[:, :5], draws[..., :5].mean(0)) and any(np.array_equal(plan[:, 5], d[:, 5]) for d in draws)
assert any(np.array_equal(combine(draws, np.ones(6), 16, 'medoid'), d) for d in draws)
close = np.r_[draws[:1] * .01, draws[1:2] * .01, draws[2:3] + 50]
assert not np.array_equal(combine(close, np.ones(6), 16, 'medoid'), close[2])
fake, renders = Fake(), Fake()
several(fake, renders, 8, 'mean', -.1, print)
total, own, found = 0, 0, {}
for r in map(json.loads, open(F / 'attempts.jsonl')):
    z, m, folder = np.load(F / 'decisions' / f"{r['attempt']}.npz"), np.load(F / 'motion' / f"{r['attempt']}.npz"), ROOT / 'data/trajectories' / r['trajectory']
    for i, (at, seed) in enumerate(zip(z['time_s'], z['seed'])):
        k = int(np.argmin(np.abs(m['time_s'] - at)))
        renders.ask(0, folder, dict(seed=int(seed), joints=m['joint_positions_rad'][k:k + 1], previous_applied=z['applied_before_rad'][i:i + 1], body_poses=m['body_poses_xyz_wxyz'][k:k + 1]))
        fake.asked.clear()
        chunk = fake.decide([None], [int(seed)])[0][0]
        near = len(fake.asked) > 1
        assert near == (fake.asked == [1, 7]) and near != np.array_equal(chunk, np.random.default_rng(int(seed)).normal(size=(50, 6)))
        total, own = total + 1, own + near
        found.setdefault('late' if r['late'] else 'rest', []).append(near)
print(f'{own} of {total} decisions of 670 on the 106 are near with open jaws;', {k: f'{np.mean(v):.0%} of {len(v)}' for k, v in found.items()})
