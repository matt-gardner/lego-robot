"""Held piece near its goal: how much of the way back does a plan go? Horizontal way only. CPU. usage: close_look.py [NAME...]"""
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

W, rng, ROWS = Path(__file__).parent, np.random.default_rng(0), (14, 29, 49)
names, SETS = sys.argv[1:] or ['k', 's1000'], os.environ.get('SETS', 'close').split(',')  # SETS=close,closemore pools both.
work = []
for s in SETS:
    part, plans = pickle.loads((W / s / 'rendered.pkl').read_bytes())[s], {n: np.load(W / f'{s}/{n}.npz') for n in names}
    plans = {n: {k: z[f'{s}_{k}'] for k in ('wanted', 'plans')} for n, z in plans.items()}
    work += [(i, row, W / f'near-{s}/trajectories', plans) for i, row in enumerate(part['rows'])]
rows = []
for i, row, where, found in work:
    t = load_trajectory(where / row['trajectory']); robot, l = robot_of(t), np.asarray(t.joint_limits); e = t.doc['correction']; g = e['from_goal_mm']
    J = lambda c: np.clip(decode_joints(np.asarray(c, float), l), l[:, 0], l[:, 1])
    tick = int(t.observation_ticks[row['frame']]); hand = lambda q: robot.hand(q) * 1e3
    still = np.linalg.norm(hand(t['tick_joint_positions_rad'][tick]) - hand(t['tick_joint_positions_rad'][max(tick - 50, 0)])) < 2
    goal = np.asarray(t.command['goal_xy']); u = goal / np.linalg.norm(goal); need = -(g['out'] * u + g['side'] * np.array([-u[1], u[0]]))  # The way the piece still has to go.
    want = J(found[names[0]]['wanted'][i]); zero = hand(want[0]); f = lambda q: np.array([(hand(q[k]) - zero) for k in ROWS])
    r = dict(pile=t.doc['pile_id'], goal=g['goal'], kind=str(e.get('kind')), off=float(np.linalg.norm(need)), still=still, need=need, u=u, want=f(want), wantjaw=np.degrees(want[14][5] - want[0][5]))
    for n in names:
        P = [J(p[i]) for p in found[n]['plans']]; r[n] = np.mean([f(p) for p in P], 0); r[n + 'jaw'] = np.mean([np.degrees(p[14][5] - want[0][5]) for p in P])
    rows.append(r)


def share(rs, n, t):
    a, b = np.array([r['need'] for r in rs]), np.array([r[n][t, :2] for r in rs])
    return (a * b).sum() / (a * a).sum()


side = [r for r in rows if r['goal'] != 'below' and 'let go' not in r['kind']]
for title, own in (('5-15 mm beside, standing', [r for r in side if r['off'] < 15 and r['still']]), ('5-15 mm beside, moving', [r for r in side if r['off'] < 15 and not r['still']]), ('15-30 mm beside, standing', [r for r in side if r['off'] >= 15 and r['still']]), ('15-30 mm beside, moving', [r for r in side if r['off'] >= 15 and not r['still']]), ('ALL BESIDE', side), ('ALL BESIDE, STANDING', [r for r in side if r['still']]), *((g, [r for r in side if r['goal'] == g]) for g in ('too_near', 'too_far', 'too_left', 'too_right'))):
    by = defaultdict(list); [by[r['pile']].append(r) for r in own]; k = list(by); D = [[r for j in rng.integers(len(k), size=len(k)) for r in by[k[j]]] for _ in range(1000)]
    print(f"{title:26} {len(own):3} answers {len(k):2} piles | planner {share(own, 'want', 0):.2f} {share(own, 'want', 1):.2f} | " + ' | '.join(f"{n} 0.5 s {share(own, n, 0):+.2f} [{np.percentile(v := [share(d, n, 0) for d in D], 2.5):+.2f} {np.percentile(v, 97.5):+.2f}], 1.0 s {share(own, n, 1):+.2f}, 1.7 s {share(own, n, 2):+.2f}, drift out {np.mean([r[n][2, :2] @ r['u'] - r['want'][2, :2] @ r['u'] for r in own]):+.1f} mm" for n in names))
low = [r for r in rows if r['goal'] == 'below']
print('goal below', len(low), '| hand height after 0.5 / 1.0 / 1.7 s, mm: planner', np.mean([r['want'][:, 2] for r in low], 0).round(1), {n: np.mean([r[n][:, 2] for r in low], 0).round(1).tolist() for n in names}, '| jaw opens in 0.5 s, degrees: planner', round(np.mean([r['wantjaw'] for r in low]), 1), {n: round(np.mean([r[n + 'jaw'] for r in low]), 1) for n in names})
