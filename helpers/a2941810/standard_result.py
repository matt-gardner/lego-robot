"""The standard test read as Matt sees it (Dec 31): success, seconds, empty closings, wrong piece carried, down but not opened, standing, others moved; and at which step the failures end.
CPU. usage: standard_result.py FOLDER [FOLDER-AFTER]   -> standard-FOLDER.json (one row a play)"""
from collections import Counter, defaultdict
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
P, W = Path(os.environ['LEGO_PLANNER']) / 'other-commands', Path(__file__).parent
UP, SHUT, LIMIT = .012, -.05, 30.


def longest(flags, t):
    best = run = 0.
    for i in range(1, len(flags)):
        run = run + t[i] - t[i - 1] if flags[i] and flags[i - 1] else 0.
        best = max(best, run)
    return round(best, 2)


def look(job):
    from push_panel import hand
    from shut_errors import planner
    folder, r = job
    base = Path(folder) if Path(folder).is_absolute() else P / folder / 'attempts'
    m, d = (np.load(base / k / f"{r['attempt']}.npz") for k in ('motion', 'decisions'))
    t, q, b = (np.asarray(m[k], float) for k in ('time_s', 'joint_positions_rad', 'body_poses_xyz_wxyz'))
    first = max(int(np.searchsorted(t, float(d['time_s'][0]) - 1e-6)), 0)
    t, q, b, jaw = t[first:] - t[first], q[first:], b[first:, :, :3], q[first:, 5]
    own, h = r['target'], np.array([hand(x) for x in q])
    right = planner(r['trajectory'].split('/')[0] + '/' + r['trajectory'].split('/')[1])
    rise = b[:, own, 2] - b[0, own, 2]
    near = np.linalg.norm(b[:, own] - h, axis=1) < .04
    holds = (rise > UP) & near & (np.abs(np.gradient(jaw)) < .05)
    held = np.flatnonzero(holds & np.r_[False, holds[:-1]])
    shuts, f = [], 1
    while f < len(q) - 1:
        if jaw[f] < jaw[f - 1] - .003:
            begin = f - 1
            while f < len(q) - 1 and jaw[f + 1] < jaw[f] - .001:
                f += 1
            if jaw[begin] - jaw[f] > .1 and jaw[f] < SHUT and np.linalg.norm(b[begin, own, :2] - h[begin, :2]) < .05 and rise[begin] < UP and not (rise[f:f + 20] > UP).any():
                there = np.linalg.norm(b[begin, own] - right[1]) < .008 if right is not None else False
                shuts.append(dict(at=round(float(t[begin]), 1), **(dict(higher=round(float(1e3 * (h[f, 2] - right[0][2])), 1), beside=round(float(1e3 * np.linalg.norm(h[f, :2] - right[0][:2])), 1)) if there else {})))
        f += 1
    others = np.delete(np.arange(b.shape[1]), own)
    shut = jaw < np.radians(12)
    carried = [(b[:, o, 2] - b[0, o, 2] > .015) & shut & (np.linalg.norm(b[:, o] - h, axis=1) < .06) & (np.linalg.norm(np.gradient(b[:, o], axis=0) - np.gradient(h, axis=0), axis=1) < .004) for o in others]
    wrong = max((longest(c, t) for c in carried), default=0.)
    still = np.zeros(len(q), bool)
    for i in range(len(q)):  # Within the last 3 s hand and jaws have stayed where they are.
        low = int(np.searchsorted(t, t[i] - 3.))
        if t[i] >= 3. and t[low] <= t[i] - 2.9:
            still[i] = np.linalg.norm(h[low:i + 1] - h[i], axis=1).max() < .004 and np.abs(q[low:i + 1] - q[i]).max() < np.radians(5)
    out = dict(start=r['start'], attempt=r['attempt'], command=r['command'], pieces=r['pieces'], own_order='matt' in r['start'], any='any' in r['start'], success=bool(r['success']), first_hold_s=round(float(t[held[0]]), 1) if len(held) else None,
               end_s=round(float(t[-1]), 1), empty=len(shuts), shuts=shuts, wrong_carried_s=wrong, stands=bool(still.any()), stands_open=bool((still & (jaw > .05)).any()),
               others_moved=int((1e3 * np.linalg.norm(b[-1] - b[0], axis=1)[others] > 20).sum()), most_moved_mm=round(float(1e3 * np.linalg.norm(b[:, others] - b[0, others], axis=2).max()), 0),
               never_shut_near=not any((jaw[1:] < SHUT) & near[1:]), failure=str((r['outcome'] or {}).get('failure')), furthest=str((r['outcome'] or {}).get('furthest')))
    if r['command'] == 'place':
        away = 1e3 * np.linalg.norm(b[:, own, :2] - np.asarray(r['goal']), axis=1)
        resting = np.zeros(len(q), bool)
        if len(held):
            for i in range(held[0] + 6, len(q)):
                resting[i] = np.abs(b[i - 5:i + 1, own] - b[i, own]).max() < .0005
        closed = jaw < (jaw[held].min() if len(held) else 0) + .06
        table = b[:, own, 2] < (b[held[0]:, own, 2].min() if len(held) else 0) + .004
        out.update(away_end_mm=round(float(away[-1]), 1), away_least_mm=round(float(away[held[0]:].min()), 1) if len(held) else None, at_goal_not_opened_s=longest(resting & closed & table & near & (away < 12), t))
    if out['success']:
        out['step'] = 'succeeded'
    elif not len(held):
        out['step'] = 'never held: ' + ('carried another piece' if wrong > .5 else 'never shut the jaws at it' if not shuts and out['never_shut_near'] else 'shut on nothing' if shuts else 'shut, but it did not hold')
    elif r['command'] == 'grasp':
        out['step'] = 'held, but lost or not kept'
    else:
        out['step'] = 'held: ' + ('at the goal, not opened or not left' if out['away_end_mm'] < 12 else 'let go or lost beside the goal' if not holds[-3:].any() else 'still in the hand at the end')
    return out


def table(rows, name):
    q = lambda x: [round(float(v), 1) for v in np.percentile(x, [25, 50, 75])] if len(x) else None
    groups = {'grasps from rest': [r for r in rows if r['command'] == 'grasp' and not r['any'] and not r['own_order']], 'places from rest': [r for r in rows if r['command'] == 'place' and not r['any'] and not r['own_order']],
              'grasps, any pose': [r for r in rows if r['command'] == 'grasp' and r['any']], 'places, any pose': [r for r in rows if r['command'] == 'place' and r['any']], "Matt's own order": [r for r in rows if r['own_order'] and '0305' not in r['start']], **{f"Matt's orders on pile_0305, place {n}": [r for r in rows if f'matt-0305-{n}-' in r['start']] for n in (48, 63)}}
    print('\n==', name)
    for group, own in groups.items():
        if not own:
            continue
        n, bad = len(own), [r for r in own if not r['success']]
        print(f"{group}: {n - len(bad)} of {n} | first hold, s (never = 30) {np.median([r['first_hold_s'] or LIMIT if r['first_hold_s'] is not None else LIMIT for r in own]):.1f} | end, s (failed = 30) {np.median([r['end_s'] if r['success'] else LIMIT for r in own]):.1f}, of successes {q([r['end_s'] for r in own if r['success']])}"
              f" | empty closings a play {np.mean([r['empty'] for r in own]):.2f}, 2 or more in {sum(r['empty'] > 1 for r in own)} | wrong piece carried {sum(r['wrong_carried_s'] > .5 for r in own)} | stands over 3 s {sum(r['stands'] for r in own)} | another moved over 20 mm {sum(r['most_moved_mm'] > 20 for r in own)}"
              + (f" | at the goal, not opened over 2 s {sum(r['at_goal_not_opened_s'] > 2 for r in own)}" if own[0]['command'] == 'place' else ''))
        print('    failures end at:', dict(Counter(r['step'] for r in bad).most_common()))
        s = [x for r in bad for x in r['shuts'][:1] if 'higher' in x]
        if s:
            high, beside = np.array([x['higher'] for x in s]), np.array([x['beside'] for x in s])
            print(f"    first empty closing of {len(s)} failures, piece where it lay: over 5 mm too high {np.mean(high > 5):.0%}, too low {np.mean(high < -5):.0%}; over 8 mm beside the proven grasp {np.mean(beside > 8):.0%}; both {np.mean((beside > 8) & (high > 5)):.0%} | medians {np.median(high):.1f} / {np.median(beside):.1f} mm")
        by = defaultdict(list)
        for r in own:
            by['80+' if r['pieces'] >= 80 else '40-79'].append(r['success'])
        print('    by pieces', {k: f'{sum(v)} of {len(v)}' for k, v in sorted(by.items())})


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        with Pool(6) as pool:
            rows = pool.map(look, [(folder, r) for r in map(json.loads, open(P / folder / 'attempts/attempts.jsonl'))], chunksize=4)
        (W / f'standard-{folder}.json').write_text(json.dumps(rows))
        table(rows, folder)
