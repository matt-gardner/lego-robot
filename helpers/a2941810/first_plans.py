"""The first plan of each played grasp, for several weights: the same start, the same noise. How much does it turn, where does the hand go, when does the jaw close, against the recording? CPU. usage: first_plans.py SET..."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

R, W = Path(os.environ['LEGO_ROOT']) / 'data/trajectories', Path(__file__).parent
T = {.5: 14, 1.: 29, 1.67: 49}
got = {}
for name in sys.argv[1:]:
    F = W / 'validation' / name
    for r in map(json.loads, open(F / 'attempts.jsonl')):
        if r['command'] != 'grasp' or not r['late'] or not (F / 'decisions' / f"{r['attempt']}.npz").exists():
            continue
        t = load_trajectory(R / r['trajectory'])
        robot = robot_of(t)
        z = np.load(F / 'decisions' / f"{r['attempt']}.npz")
        start, told, phase = r['outcome']['late_start']['tick'], np.asarray(t['requested_joint_targets_rad']), np.asarray(t['tick_phase'])
        close = int(np.flatnonzero(phase == 'close')[0])
        teacher = told[np.minimum(start + np.rint(np.arange(1, 51) / 30 / .002).astype(int) - 1, len(told) - 1)]
        plan, now = np.asarray(z['plan_rad'][0], float), np.asarray(z['applied_before_rad'][0], float)
        hands = lambda q: np.array([robot.hand(x) for x in q]) * 1e3
        a, b, here = hands(plan), hands(teacher), hands(now[None])[0]
        final = hands(told[close][None])[0]
        shut = lambda q: next((i / 30 for i, x in enumerate(np.degrees(q[:, 5])) if x < np.degrees(now[5]) - 6), np.inf)
        row = dict(kind=r['kind'], ok=r['success'], turn={s: np.degrees(plan[i, 4] - now[4]) for s, i in T.items()}, teacher={s: np.degrees(teacher[i, 4] - now[4]) for s, i in T.items()}, joints=np.degrees(np.abs(plan - teacher)), off={s: a[i] - b[i] for s, i in T.items()},
                   left={s: np.linalg.norm(a[i] - final) for s, i in T.items()}, left_teacher={s: np.linalg.norm(b[i] - final) for s, i in T.items()}, shut=shut(plan), shut_teacher=shut(teacher), pile=r['pile'])
        got.setdefault((r['start'], r['kind'], r['repeat']), {})[name] = row
both = {k: v for k, v in got.items() if len(v) == len(sys.argv) - 1}
print(len(both), 'starts with a first plan of all')
for title, use in (('planner turns < 10 deg within 1.7 s', lambda x: max(map(abs, x['teacher'].values())) < 10), ('planner turns 10 deg or more', lambda x: max(map(abs, x['teacher'].values())) >= 10), ('planner closes within 1.7 s', lambda x: x['shut_teacher'] < 2)):
    print('==', title)
    for name in sys.argv[1:]:
        own = [v[name] for v in both.values() if use(v[name])]
        if not own:
            continue
        m = lambda k, s: np.array([x[k][s] for x in own])
        print(f'{name:8} {len(own):3} | turn asked beyond the planner: ' + ', '.join(f'{s} s mean {np.mean(m("turn", s) - m("teacher", s)):+.1f} spread {np.std(m("turn", s) - m("teacher", s)):.1f} |.| {np.mean(np.abs(m("turn", s) - m("teacher", s))):.1f}' for s in T)
              + ' | hand off the planner, mm: ' + ', '.join(f'{s} s flat {np.mean([np.linalg.norm(x["off"][s][:2]) for x in own]):.1f} height {np.mean([x["off"][s][2] for x in own]):+.1f}' for s in T) + ' | still to go at 1.67 s, median ' + f'{np.median(m("left", 1.67)):.1f} (planner {np.median(m("left_teacher", 1.67)):.1f})')
        print(' ' * 13 + f'jaw closes in the plan: {np.mean([x["shut"] < 2 for x in own]):.0%} (planner {np.mean([x["shut_teacher"] < 2 for x in own]):.0%}), median when {np.median([x["shut"] for x in own if x["shut"] < 2] or [np.nan]):.2f} s (planner {np.median([x["shut_teacher"] for x in own if x["shut_teacher"] < 2] or [np.nan]):.2f}) | error by joint, deg', np.mean([x['joints'].mean(0) for x in own], 0).round(1).tolist())
