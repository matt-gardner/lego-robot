"""What the readable direction is worth, before any training. CPU. usage: lie_worth.py

1. Live: the number from the box the policy really got in stored attempts, against the number from the recorded poses.
2. The planner's turn: angle from the jaws now to the jaws when they close (both seen in the hand's plane), against what the number says (jaws close across the long side).
"""
from collections import defaultdict
import json, os, pickle, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from so101.arm_planner import surface_points
from so101.control_model.live_amodal import sight
from so101.control_model.modeling_entity_smolvla import lie_between_jaws
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory
W, ROOT, rng = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), np.random.default_rng(0)
rig = json.loads(np.load('/Users/matt/lego-robot-sft-next/src/so101/renderer_profiles/dense_arm_visual_v1.npz')['meta'].item())['camera']
worst, n = [], 0
for line in list(map(json.loads, open(W / 'rollouts-m/attempts.jsonl')))[:40]:
    if line['command'] == 'view': continue
    z, m, t = np.load(W / f"rollouts-m/decisions/{line['attempt']}.npz"), np.load(W / f"rollouts-m/motion/{line['attempt']}.npz"), load_trajectory(ROOT / 'data/trajectories' / line['trajectory'])
    cloud = surface_points(t.pile.part_bytes[line['target']])
    for d, s in enumerate(z['time_s']):
        f = int(np.abs(m['time_s'] - s).argmin()); link, body = m['arm_poses_xyz_wxyz'][f, 4], m['body_poses_xyz_wxyz'][f, line['target']]
        turn, lies = (Rotation.from_quat(np.roll(p[3:], -1)).as_matrix() for p in (link, body)); slot = list(z['roles'][d]).index('object')
        box = np.array(sight(cloud @ lies.T + body[:3], lies @ ((cloud.min(0) + cloud.max(0)) / 2) + body[:3], link[:3] + turn @ rig['pos'], turn @ rig['rot']))
        a, b = lie_between_jaws(torch.tensor(np.stack([z['entity_box'][d, slot], box]), dtype=torch.float32)).numpy(); worst.append(np.abs(a - b).max()); n += 1
print(f'live against recorded poses: {n} decisions of attempts-5; difference of the two numbers median {np.median(worst):.4f}, 99% {np.percentile(worst, 99):.4f}, largest {max(worst):.4f}')

K = pickle.loads((W / 'turn/rendered.pkl').read_bytes()); win = json.loads((W / 'score/windows.json').read_text()); from so101.sft_view import SftView, current
trees = {'eval': 'eval', 'turneval': 'turneval', 'train': 'train', 'turntrain': 'turntrain'}; reports = {v: SftView(W / f'near-{v}/sft/revisions' / current(W / f'near-{v}/sft')).report for v in trees}
two = lambda a: np.array([np.cos(2 * a), np.sin(2 * a)]); apart = lambda a, b: np.degrees(np.abs((a - b + np.pi / 2) % np.pi - np.pi / 2)); data = {}
for part in ('train', 'eval'):
    out = []
    for key, s in zip(K[part]['keys'], K[part]['samples']):
        if key[0] == 'ordinary': w = win[key[1]]; t = load_trajectory(ROOT / 'data/trajectories' / w['trajectory']); f = int(round(w['tick'] * .06))
        else: r = reports[key[0]]; t = load_trajectory(W / f'near-{key[0]}/trajectories' / r['recordings'][key[1]]['trajectory']); f = r['corrections'][key[1]]['decision_frame']
        tick = int(t.observation_ticks[f]); c = np.flatnonzero(t['tick_phase'][tick:] == 'close')
        if not len(c): continue
        robot = robot_of(t); q = t['tick_joint_positions_rad']; now, end = robot.frames(q[tick])[4][1], robot.frames(q[tick + c[0]])[4][1]; v = now.T @ end[:, 0]
        if np.linalg.norm(v[:2]) < .5: continue
        b = s['entity_box'][[x == 'object' for x in s['roles']].index(True)]; out.append((np.arctan2(v[1], v[0]), *lie_between_jaws(b).numpy(), *b.numpy(), *s['history_state'].numpy()[-1], t.doc['pile_id'], c[0] * .002, key[0]))
    data[part] = out
g = {p: np.array([r[:18] for r in d], float) for p, d in data.items()}; pile = {p: np.array([r[18] for r in d]) for p, d in data.items()}
E, T = g['eval'], g['train']; left = apart(E[:, 0], 0); e = np.hypot(E[:, 1], E[:, 2]); says = np.arctan2(E[:, 2], E[:, 1]) / 2 + np.pi / 2


def ci(v, p):
    by = defaultdict(list); [by[a].append(b) for a, b in zip(p, v)]; k = list(by); d = [np.mean(np.concatenate([by[k[j]] for j in rng.integers(len(k), size=len(k))])) for _ in range(1000)]; return f'{np.mean(v):.2f} [{np.percentile(d, 2.5):.2f} {np.percentile(d, 97.5):.2f}]'


print(f'planner turns to its grasp: {len(E)} evaluation states; {np.mean(left > 15):.0%} have over 15 deg to go')
for title, m in (('all', e >= 0), ('clearly long (>.6)', e > .6), ('somewhat long (.3-.6)', (e > .3) & (e <= .6)), ('near-square (<.3)', e <= .3)):
    m = m & (left > 15)
    if m.sum() < 8: continue
    x = apart(says[m], E[m, 0]); print(f'  {title:24} {m.sum():3} states | the number, read directly (across the long side): within 15 deg of the planner {ci(x < 15, pile["eval"][m])}, or along it {np.mean(np.minimum(x, 90 - x) < 15):.2f} | staying as it is: 0.00, at random: 0.17')


def ridge(cols, name):
    X, Q = T[:, cols], E[:, cols]; mu, sd = X.mean(0), X.std(0) + 1e-6; X, Q = (X - mu) / sd, (Q - mu) / sd; Y = np.array([two(a) for a in T[:, 0]]); fold = {k: i % 5 for i, k in enumerate(sorted(set(pile['train'])))}; f = np.array([fold[k] for k in pile['train']]); best = None
    K = lambda a, b, w: np.exp(-((a[:, None] - b[None]) ** 2).mean(-1) / (2 * w * w))
    for w in (.3, .6, 1, 2):
        G = K(X, X, w)
        for lam in (.01, .1, 1, 10):
            err = sum(((G[np.ix_(f == i, f != i)] @ np.linalg.solve(G[np.ix_(f != i, f != i)] + lam * np.eye((f != i).sum()), Y[f != i] - Y.mean(0)) + Y.mean(0) - Y[f == i]) ** 2).sum() for i in range(5))
            if best is None or err < best[0]: best = err, w, lam
    _, w, lam = best; P = K(Q, X, w) @ np.linalg.solve(K(X, X, w) + lam * np.eye(len(X)), Y - Y.mean(0)) + Y.mean(0); a = np.arctan2(P[:, 1], P[:, 0]) / 2; ok = apart(a, E[:, 0]) < 15; m = left > 15
    print(f'  fitted on training piles, {name:28} right within 15 deg where over 15 are to go: all {ci(ok[m], pile["eval"][m])}, long {np.mean(ok[m & (e > .6)]):.2f}, near-square {np.mean(ok[m & (e <= .3)]):.2f}; explained {1 - ((P - np.array([two(x) for x in E[:, 0]])) ** 2).sum() / ((np.array([two(x) for x in E[:, 0]]) - np.array([two(x) for x in E[:, 0]]).mean(0)) ** 2).sum():.2f}')


ridge(list(range(12, 18)), 'joints alone'); ridge(list(range(3, 12)), 'the box as it is'); ridge([1, 2], 'the two new numbers'); ridge([1, 2, *range(12, 18)], 'new numbers + joints')
