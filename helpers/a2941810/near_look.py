"""Reads what near.py found. CPU. usage: near_look.py

1. Pull back: share of the planner's way that a plan of each weights goes, by length of that way.
2. Can the offset of the hand from its grasp be read off: ridge regressions fitted on training piles, tested on the evaluation piles.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory

W, ROOT, rng = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), np.random.default_rng(0)
kept, found = pickle.loads((W / 'near/rendered.pkl').read_bytes()), {n: np.load(W / f'near/{n}.npz') for n in ('k', 's1000')}
ROWS = (14, 29, 49)


def parts(at, ref):
    u = ref[:2] / np.linalg.norm(ref[:2]); d = (at - ref) * 1e3
    return np.array([d[:2] @ u, d[2], d[1] * u[0] - d[0] * u[1]])


truth = {}
for part in ('eval', 'train'):
    rows = []
    for i, row in enumerate(kept[part]['rows']):
        t = load_trajectory(W / f'near-{part}/trajectories' / row['trajectory']); robot, limits = robot_of(t), np.asarray(t.joint_limits)
        joints = lambda c: np.clip(decode_joints(np.asarray(c, float), limits), limits[:, 0], limits[:, 1])
        tick = int(t.observation_ticks[row['frame']]); close = np.flatnonzero(t['tick_phase'][tick:] == 'close')
        r = dict(pile=t.doc['pile_id'], made=str(t.doc['correction'].get('kind')), ok=len(close) > 0)
        if len(close):
            r['offset'] = parts(robot.hand(t['tick_joint_positions_rad'][tick]), robot.hand(t['tick_joint_positions_rad'][tick + close[0]]))
            r['turn'] = np.degrees(t['tick_joint_positions_rad'][tick] - t['tick_joint_positions_rad'][tick + close[0]])[:5]
        r['close_s'] = close[0] * .002 if len(close) else np.nan
        if part == 'eval':
            want = joints(found['k']['eval_wanted'][i]); zero = robot.hand(want[0])
            r['want'] = np.array([parts(robot.hand(want[k]), zero) for k in ROWS])
            for n in found:
                r[n] = np.mean([[parts(robot.hand(joints(plan[i])[k]), zero) for k in ROWS] for plan in found[n]['eval_plans']], 0)
                r[n + 'jaw'] = np.mean([joints(plan[i])[:, 5].min() for plan in found[n]['eval_plans']])
        rows.append(r)
    truth[part] = rows

rows = truth['eval']; piles = sorted({r['pile'] for r in rows})
size = np.array([np.linalg.norm(r['want'][2]) for r in rows]); off = np.array([np.linalg.norm(r['offset']) if r['ok'] else np.nan for r in rows])
print(len(rows), 'evaluation states on', len(piles), 'piles; planner way in 1.7 s, mm, 10/50/90%:', np.percentile(size, (10, 50, 90)).round(1), '; hand off its grasp:', np.nanpercentile(off, (10, 50, 90)).round(1), '; jaw closes after s:', np.nanpercentile([r['close_s'] for r in rows], (10, 50, 90)).round(2))


def share(rs, n, t):
    a, b = np.array([r['want'][t] for r in rs]).ravel(), np.array([r[n][t] for r in rs]).ravel()
    return (a @ b) / max(a @ a, 1e-9)


print('PULL BACK: share of the planner\'s way gone, 1 = like the planner (mean of 4 draws; ranges over piles)')
for low, high in ((0, 3), (3, 15), (15, 40), (3, 40)):
    own = [r for r, s in zip(rows, size) if low <= s < high]; by = defaultdict(list); [by[r['pile']].append(r) for r in own]; keys = list(by)
    if len(own) < 5: continue
    if low == 0:
        print(f'  planner stays (<3 mm), {len(own)}: movement of the plan out/up/side after 0.5 s and 1.7 s', {n: [np.mean([r[n][t] for r in own], 0).round(1).tolist() for t in (0, 2)] for n in found}); continue
    draws = [[r for j in rng.integers(len(keys), size=len(keys)) for r in by[keys[j]]] for _ in range(1000)]
    for t, s in enumerate(('0.5 s', '1.0 s', '1.7 s')):
        line = [f"{n} {share(own, n, t):+.2f} [{np.percentile(v := [share(d, n, t) for d in draws], 2.5):+.2f} {np.percentile(v, 97.5):+.2f}]" for n in found]
        gain = [share(d, 's1000', t) - share(d, 'k', t) for d in draws]
        print(f'  way {low}-{high} mm, {len(own):2} states, {len(keys)} piles, {s}:', ' | '.join(line), f"| new-k [{np.percentile(gain, 2.5):+.2f} {np.percentile(gain, 97.5):+.2f}] | error of the plan out/up/side", {n: np.mean([r[n][t] - r['want'][t] for r in own], 0).round(1).tolist() for n in found})

# ------------------------------------------------ can it be read off
use = {p: np.array([r['ok'] and np.linalg.norm(r['offset']) < 60 for r in truth[p]]) for p in truth}
Y = {p: np.array([r['offset'] for r, u in zip(truth[p], use[p]) if u]) for p in truth}
G = np.array([r['pile'] for r, u in zip(truth['train'], use['train']) if u]); T = np.array([r['pile'] for r, u in zip(truth['eval'], use['eval']) if u])


def given(part):
    out = []
    for s, u in zip(kept[part]['samples'], use[part]):
        if u:
            slot = [r == 'object' for r in s['roles']].index(True)
            out.append(np.r_[s['entity_box'][slot].numpy(), s['history_state'].numpy()[-1], s['history_action'].numpy()[-1]])
    return np.array(out)


def kernel(a, b, width):
    return np.exp(-((a[:, None] - b[None]) ** 2).mean(-1) / (2 * width ** 2)) if width else a @ b.T / a.shape[1]


def regress(X, name):
    a, b = X['train'].astype(float), X['eval'].astype(float); m, s = a.mean(0), a.std(0) + 1e-6; a, b = (a - m) / s, (b - m) / s
    mean, groups, best = Y['train'].mean(0), np.array(sorted(set(G))), None
    fold = {g: i % 5 for i, g in enumerate(rng.permutation(groups))}; f = np.array([fold[g] for g in G])
    for width in (0, .5, 1, 2):
        K = kernel(a, a, width)
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1, 10):
            e = 0.
            for i in range(5):
                tr, te = f != i, f == i; w = np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(tr.sum()), Y['train'][tr] - mean); e += ((K[np.ix_(te, tr)] @ w + mean - Y['train'][te]) ** 2).sum()
            if best is None or e < best[0]: best = e, width, lam
    _, width, lam = best
    w = np.linalg.solve(kernel(a, a, width) + lam * np.eye(len(a)), Y['train'] - mean); guess = kernel(b, a, width) @ w + mean
    wrong, none = guess - Y['eval'], mean - Y['eval']; keys = sorted(set(T)); near = np.linalg.norm(Y['eval'], axis=1) < 20
    r2 = 1 - (wrong ** 2).sum(0) / ((Y['eval'] - Y['eval'].mean(0)) ** 2).sum(0)
    draws = []
    for _ in range(1000):
        i = np.concatenate([np.flatnonzero(T == keys[j]) for j in rng.integers(len(keys), size=len(keys))]); draws.append(1 - (wrong[i] ** 2).sum() / ((Y['eval'][i] - Y['eval'][i].mean(0)) ** 2).sum())
    print(f"  {name:44} explained {1 - (wrong ** 2).sum() / ((Y['eval'] - Y['eval'].mean(0)) ** 2).sum():.2f} [{np.percentile(draws, 2.5):.2f} {np.percentile(draws, 97.5):.2f}] | out/up/side {r2.round(2).tolist()} | typical error {np.median(np.linalg.norm(wrong, axis=1)):.1f} mm (guessing the mean {np.median(np.linalg.norm(none, axis=1)):.1f}); within 20 mm {np.median(np.linalg.norm(wrong[near], axis=1)):.1f} ({np.median(np.linalg.norm(none[near], axis=1)):.1f}) | width {width} lam {lam}")


print(f"CAN IT BE READ OFF: offset of the hand from its grasp; fitted on {len(Y['train'])} states of {len(set(G))} training piles, tested on {len(Y['eval'])} of {len(set(T))} evaluation piles")
box = {p: given(p) for p in truth}
regress({p: box[p][:, 9:] for p in truth}, 'joints alone'); regress({p: box[p][:, :9] for p in truth}, 'box alone'); regress(box, 'box + joints')
for n in found:
    for key, text in (('object', 'object token after the big model'), ('prefix', 'pictures, words, joints there, averaged'), ('action', 'action part, first 0.5 s')):
        regress({p: found[n][f'{p}_{key}'][use[p]] for p in truth}, f'{n}: {text}')
vis = np.array([s['entity_visibility'][[r == 'object' for r in s['roles']].index(True)].item() for s in kept['eval']['samples']])
print('visible share of the piece in the picture, 10/25/50/75%:', np.percentile(vis, (10, 25, 50, 75)).round(2), '; less than 20% visible:', (vis < .2).mean().round(2))
for n in found:
    print(n, 'pull back 3-40 mm at 0.5 s, by visibility: hardly visible', *(f"{share(o, n, 0):+.2f} ({len(o)})" for o in ([r for r, v, s in zip(rows, vis, size) if v < .2 and 3 <= s < 40], [r for r, v, s in zip(rows, vis, size) if v >= .2 and 3 <= s < 40]) if o), '<- then visible')
