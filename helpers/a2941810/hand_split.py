"""The grasp error at the hand in millimetres, level and height apart, beside the planner's own hand; needs what turn_split.py kept. CPU only. usage: hand_split.py BASE
Per state: size of one draw's error, the part all draws share (middle of the draws) and the scatter of the draws. Paired with BASE, ranges over piles."""
import json
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Users/matt/lego-robot-next/src']
import numpy as np

from so101.off_path import robot_of
from so101.trajectory_data import decode_actions, decode_joints, load_trajectory

W, ROOT, AHEAD = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), (15, 30, 50)
F, at, base = W / 'validation/r2-old', [a - 1 for a in AHEAD], sys.argv[1]
want, piles, phases, seen, robots = [], [], [], set(), {}
for r in map(json.loads, open(F / 'attempts.jsonl')):  # The same rows in the same order as turn_split.py.
    if r['start'] in seen or not r['late']:
        continue
    seen.add(r['start'])
    t = load_trajectory(ROOT / 'data/trajectories' / r['trajectory'])
    told, tick = np.asarray(t['requested_joint_targets_rad']), r['outcome']['late_start']['tick']
    want.append(told[np.minimum(tick + np.rint(np.arange(1, 51) / 30 / .002).astype(int) - 1, len(told) - 1)][at])
    robots[t.doc['robot_sha256']] = robot_of(t)
    piles.append(r['pile']), phases.append('106 ' + str(r['late']['phase']))
rendered, about = pickle.loads((W / 'score/rendered.pkl').read_bytes()), json.loads((W / 'score/states.json').read_text())
st = json.loads((ROOT / 'outputs/entity-sft-corrections-2-same-model/training/metadata.json').read_text())['normalization']
for sample, limits, moment, pile in zip(rendered['samples'], rendered['limits'], about['moments'], about['piles'], strict=True):
    if sample['task'] == 'grasp':
        last = np.asarray(sample['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])
        want.append(decode_joints(decode_actions(np.asarray(sample['actions'])[..., :6], last.astype(np.float32), st), limits)[at])
        piles.append(pile), phases.append(moment)
want, piles, phases, robot = np.array(want), np.array(piles), np.array(phases), next(iter(robots.values()))
again = np.array([[robot.hand(q) for q in rows] for rows in want]) * 1e3
for other in robots.values():
    assert np.abs(other.hand(want[0, 0]) * 1e3 - again[0, 0]).max() < .01, 'another robot'
arms = dict(np.load(W / 'turn-split-joints.npz'))
assert np.abs(np.degrees(want[..., 4]) - np.degrees(want[:, :1, 4]) - (lambda n: n - n[:, :1])(np.load(W / 'turn-split.npz')['needed'])).max() < .01, 'other rows than turn_split.py'
rng, table = np.random.default_rng(5), {}
for name, arm in arms.items():
    e = np.array([[[robot.hand(q) for q in draw] for draw in state] for state in arm]) * 1e3 - again[:, None]
    mean = e.mean(1)
    table[name] = {'level, one draw': np.linalg.norm(e[..., :2], axis=-1).mean(1), 'level, shared': np.linalg.norm(mean[..., :2], axis=-1), 'level, scatter': np.sqrt(e[..., :2].var(1).sum(-1)),
                   'height, one draw': np.abs(e[..., 2]).mean(1), 'height, shared': np.abs(mean[..., 2]), 'height, signed': mean[..., 2], 'height, scatter': np.sqrt(e[..., 2].var(1)),
                   'turn, one draw (deg)': np.abs(np.degrees(arm[..., 4] - want[:, None, :, 4])).mean(1)}
test, near = np.char.startswith(phases, '106'), np.array([p.split()[-1] in ('hovering', 'lift', 'late') or p.startswith('106') for p in phases])
for label, own in (('106, late starts', test), ('corrections that only judge, near the piece', ~test & near), ('corrections that only judge, further away', ~test & ~near)):
    names = np.unique(piles[own])
    print(f'== {label}: {own.sum()} states, {len(names)} piles; after 0.5 / 1 / 1.67 s, mm')
    weight = np.array([np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names)) for _ in range(4000)])
    for key in table[base]:
        for name in table:
            x = table[name][key][own]
            line = f'   {key:22} {name:8} ' + ' / '.join(f'{v:5.1f}' for v in x.mean(0))
            if name != base:
                d = x - table[base][key][own]
                total, n = np.array([d[piles[own] == p].sum(0) for p in names]), np.array([(piles[own] == p).sum() for p in names])
                low, high = np.percentile(weight @ total / (weight @ n)[:, None], [2.5, 97.5], axis=0)
                line += f' | against {base} ' + ' / '.join(f'{a:+.1f} [{b:+.1f}, {c:+.1f}]' for a, b, c in zip(d.mean(0), low, high))
            print(line)
