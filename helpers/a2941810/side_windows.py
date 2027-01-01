"""Hands low beside the told piece that have to move sideways before they close (Dec 29: two in three failed grasps in heaps of 40+ close in the wrong place). For fast_mix2.py (SIDE=FILE.pt ..., SIDES=4), whole samples as fresh_render.py makes them.
Taught: a pile, then one of its windows. Asked (piles with sha256 % 5 == 0, never taught here; 40 pieces or more): where does the hand end, against where the planner's does; and does it wait or close early.
usage: side_windows.py FILE.pt ...     what the files hold, no model"""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

import lie_probe as l
import quick
from so101.trajectory_data import decode_actions

LOW, LEAST, MOST = 15, 5, 35  # mm: above the plan's lowest point; sideways until the jaws begin to close, or the plan's end.
sizes = {}


def pieces(pile):
    if pile not in sizes:
        sizes[pile] = len(json.loads((l.P / 'data/piles' / pile / 'pile.json').read_text())['plan'])
    return sizes[pile]


def last_of(x, statistics):
    return (np.asarray(x['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32)


def ends(robot, plan, last, until=None):
    """Hand before the plan and where it is when the jaws begin to close (or at row ``until``), mm, and that row."""
    shut = np.flatnonzero(plan[:, 5] < last[5] - .1)
    row = until if until is not None else int(shut[0]) if len(shut) and last[5] >= quick.BELOW else len(plan) - 1
    return robot.hand(last)[:3] * 1000, robot.hand(plan[row])[:3] * 1000, row


def measured(windows, statistics):
    """Each with what the planner does: way sideways, height above the lowest point, kind of the rows carried out."""
    measure, plans, lasts = quick.Quick(), [], []
    for x in windows:
        last = last_of(x, statistics)
        plans.append(quick.radians(decode_actions(np.asarray(x['sample']['actions'], np.float32)[..., :6], last, statistics)))
        lasts.append(quick.radians(last))
    first, way, drop, turn = measure(np.array(plans), np.array(lasts))
    out = []
    for x, plan, last, f, does in zip(windows, plans, lasts, first, quick.kind(first, way, drop, turn)):
        begin, end, row = ends(measure.robot, plan, last)
        lowest = min(measure.robot.hand(q)[2] for q in plan[::5]) * 1000
        out.append(dict(x, does=str(does), first=int(f), until=row, begin=begin, end=end, side=float(np.linalg.norm((end - begin)[:2])), above=float(begin[2] - lowest), pieces=pieces(x['pile'])))
    return out


def group(windows, statistics):
    """(per pile the windows to teach, the ones to ask)."""
    rows = [x for x in measured(windows, statistics) if x['sample']['task'] == 'grasp']
    held = lambda pile: int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0
    taught, asked, of_pile = defaultdict(list), [], Counter()
    for x in rows:
        if not held(x['pile']) and x['first'] >= 0 and x['does'] != 'waits':  # Not closed already; and nothing is taught in which nothing happens in the rows carried out.
            taught[x['pile']].append(x)
    own = [x for x in rows if held(x['pile']) and x['pieces'] >= 40 and x['above'] <= LOW and LEAST <= x['side'] <= MOST and x['first'] >= 0]
    for i in np.random.default_rng(11).permutation(len(own)):
        if of_pile[own[i]['pile']] < 3 and len(asked) < 120:
            of_pile[own[i]['pile']] += 1
            asked.append(own[i])
    return [own for _, own in sorted(taught.items())], asked


def judged(rows, chunks, statistics):
    """``chunks``: [noise, row, 50, 6] of the model. Off: how far beside the planner's point the hand is at the row where the planner closes. Goes: the share of the planner's sideways way it makes."""
    measure, off, goes, begins, waits = quick.Quick(), [], [], [], []
    for k, x in enumerate(rows):
        last, way = last_of(x, statistics), (x['end'] - x['begin'])[:2]
        plans = quick.radians(np.array([decode_actions(c, last, statistics) for c in chunks[:, k]]))
        at = np.array([ends(measure.robot, p, quick.radians(last), x['until'])[1][:2] for p in plans])
        off.append(float(np.mean(np.linalg.norm(at - x['end'][:2], axis=1))))
        goes.append((float(np.dot(at.mean(0) - x['begin'][:2], way)), float(np.dot(way, way))))
        first, w, drop, turn = measure(plans, np.repeat(quick.radians(last)[None], len(plans), 0))
        waits.append(np.mean(quick.kind(first, w, drop, turn) == 'waits'))
        begins.append(np.mean((first >= 0) & (first < 15)))
    goes, names, rng = np.array(goes), np.array([x['pile'] for x in rows]), np.random.default_rng(0)
    slope = lambda i: float(goes[i, 0].sum() / goes[i, 1].sum())
    piles = np.unique(names)
    spread = [slope(np.concatenate([np.flatnonzero(names == p) for p in rng.choice(piles, len(piles))])) for _ in range(400)]
    soon = np.array([0 <= x['first'] < 15 for x in rows])
    part = lambda values, which: round(float(np.mean(np.array(values)[which])), 3) if which.any() else None
    return dict(off_mm=round(float(np.median(off)), 1), over_8mm=round(float(np.mean(np.array(off) > 8)), 3), goes=round(slope(np.arange(len(rows))), 3), range=np.percentile(spread, (2.5, 97.5)).round(2).tolist(), waits=round(float(np.mean(waits)), 3), planner_waits=round(float(np.mean([x['does'] == 'waits' for x in rows])), 3), closes_where_planner_does=part(begins, soon), closes_too_early=part(begins, ~soon), of=len(rows), piles=len(piles))


if __name__ == '__main__':
    import torch
    statistics = json.loads((l.ROOT / 'outputs' / l.WINNER / 'metadata.json').read_text())['normalization']
    for file in sys.argv[1:]:
        windows = torch.load(file, weights_only=False)
        rows = measured([x for x in windows if x['sample']['task'] == 'grasp'], statistics)
        taught, asked = group(windows, statistics)
        size = lambda n: '80+' if n >= 80 else '40-79' if n >= 40 else '<40'
        print(file, len(windows), 'windows,', len(rows), 'of grasps |', dict(Counter(x['does'] for x in rows)), '| low and 5-35 mm sideways', dict(Counter(size(x['pieces']) for x in rows if x['above'] <= LOW and LEAST <= x['side'] <= MOST)), '| taught', sum(map(len, taught)), 'on', len(taught), 'piles | asked', len(asked), 'on', len({x['pile'] for x in asked}))
