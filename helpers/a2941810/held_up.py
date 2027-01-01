"""Is a hovering hand held up? While it stands at the piece with open jaws: how far under the hand its order lies (the last applied targets), in Matt's tries and in ours. usage: held_up.py"""
import json
import os
from pathlib import Path

import numpy as np

import why_hovers as h
from push_panel import hand

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'


def look(m, own):
    q, bodies, applied = (np.asarray(m[k], float) for k in ('joint_positions_rad', 'body_poses_xyz_wxyz', 'applied_joint_targets_rad'))
    piece, point = bodies[:, own, :3], np.array([hand(j) for j in q])
    ticks = np.minimum(np.round(np.arange(len(q)) / 30 / .002).astype(int), len(applied))
    want = np.array([hand(applied[max(t, 1) - 1]) for t in ticks])
    lifted = np.flatnonzero(piece[:, 2] > piece[0, 2] + .015)
    end = lifted[0] if len(lifted) else len(q)
    near = (np.linalg.norm((point - piece)[:end, :2], axis=1) < .03) & ((point - piece)[:end, 2] < .035) & (q[:end, 5] > -.05)
    near[:3] = False
    under = 1000 * (point - want)[:end, 2]
    return near.sum() / 30, under[near]


def line(name, found):
    long = [(s, u) for s, u in found if s > 3]
    held = [np.median(u) for _, u in long]
    print(name, len(found), 'tries,', len(long), 'at the piece over 3 s with open jaws | the order lies under the hand by mm, median of each try', np.percentile(held, [10, 25, 50, 75, 90]).round(1).tolist() if held else '-', '| 4 mm or more in', sum(x >= 4 for x in held), '| share of that time 4 mm or more', round(float(np.mean([(u >= 4).mean() for _, u in long])), 2) if long else '-')


mine = []
for f in sorted(h.PLAYS.glob('20261231-0[89]*')):
    p = json.loads((f / 'play.json').read_text())
    if p['model'] == 'planner' or not p.get('ended') or p['ended']['command'] not in ('grasp', 'place'):
        continue
    s, u = look(np.load(f / 'motion.npz'), p['ended']['target'])
    mine.append((s, u))
    if s > 3:
        print('  ', f.name[9:], p['ended']['success'], round(s, 1), 's, order under the hand mm', np.percentile(u, [10, 50, 90]).round(1).tolist())
line("Matt's", mine)
for folder in ('ways-a', 'ways-b', 'ways-c', 'practice-3'):
    rows = [r for r in map(json.loads, (P / folder / 'attempts/attempts.jsonl').read_text().splitlines()) if r['success'] is not None and r['command'] in ('grasp', 'place')]
    for won in (True, False):
        line(f"{folder} {'success' if won else 'failed '}", [look(np.load(P / folder / 'attempts/motion' / f"{r['attempt']}.npz"), r['target']) for r in rows if bool(r['success']) == won])
