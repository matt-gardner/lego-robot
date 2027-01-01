"""What goes wrong in own plays, for the coordinator (Dec 31, after Matt's three places on pile_0228):
1. every closing at the piece while it still lies there: how high is the hand against the planner's own grasp of the same piece in the start's recording, for closings that hold and for empty ones;
2. another piece carried in the jaws; 3. places: the piece is down at the goal and the jaws never open.
CPU. usage: shut_errors.py FOLDER ..."""
from collections import Counter, defaultdict
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
P = Path(os.environ['LEGO_PLANNER'])
SHUT, UP, STILL = -.05, .012, .006


def planner(trajectory):
    """Hand point and piece at the planner's closing that then holds."""
    from push_panel import hand
    from so101.trajectory_data import load_trajectory
    t = load_trajectory(P / 'other-commands/rl-starts-1/data/trajectories' / trajectory)
    q, own = np.asarray(t['joint_positions_rad'], float), t.command['target_index']
    b = np.asarray(t['body_poses_xyz_wxyz'], float)[:, own, :3]
    up = np.flatnonzero(b[:, 2] > b[0, 2] + UP)
    if not len(up):
        return None
    f = up[0]
    while f > 0 and b[f - 1, 2] > b[0, 2] + .002:
        f -= 1
    return hand(q[max(f - 1, 0)]), b[max(f - 1, 0)]


def look(job):
    from push_panel import hand
    folder, r = job
    m = np.load(P / 'other-commands' / folder / 'attempts/motion' / f"{r['attempt']}.npz")
    q, b, t = np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float)[..., :3], np.asarray(m['time_s'], float)
    own, jaw = r['target'], q[:, 5]
    out = dict(folder=folder, attempt=r['attempt'], start=r['start'], command=r['command'], success=r['success'], pieces=r['pieces'], closings=[])
    right = planner(r['trajectory']) if r['command'] in ('grasp', 'place') else None
    h = np.array([hand(x) for x in q])
    if right is not None:
        f = 1
        while f < len(q) - 1:
            # A closing: from open the jaws shut by 6 degrees or more.
            if jaw[f] < jaw[f - 1] - .003:
                begin = f - 1
                while f < len(q) - 1 and jaw[f + 1] < jaw[f] - .001:
                    f += 1
                if jaw[begin] - jaw[f] > .1 and np.linalg.norm(b[begin, own, :2] - h[begin, :2]) < .04 and abs(h[begin, 2] - b[begin, own, 2]) < .06 and b[begin, own, 2] < b[0, own, 2] + UP:
                    later = slice(f, min(f + 75, len(q)))
                    shut = np.flatnonzero(jaw[later] > jaw[f] + .1)
                    last = f + (shut[0] if len(shut) else later.stop - f - 1)
                    holds = b[f:last + 1, own, 2].max() > b[f, own, 2] + UP if last > f else False
                    lifted = np.flatnonzero((b[f:last + 1, :, 2].max(0) > b[f, :, 2] + UP))
                    there = np.linalg.norm(b[begin, own] - right[1]) < STILL
                    out['closings'].append(dict(time_s=round(float(t[begin]), 2), holds=bool(holds), empty=bool(jaw[f] < SHUT), other=[int(x) for x in lifted if x != own] if not holds else [], piece_there=bool(there),
                                                higher_mm=round(float(1e3 * (h[f, 2] - right[0][2])), 1), above_middle_mm=round(float(1e3 * (h[f, 2] - b[f, own, 2])), 1), planner_above_middle_mm=round(float(1e3 * (right[0][2] - right[1][2])), 1),
                                                beside_mm=round(float(1e3 * np.linalg.norm(h[f, :2] - right[0][:2])), 1)))
            f += 1
    if r['command'] == 'place':
        away = 1e3 * np.linalg.norm(b[:, own, :2] - np.asarray(r['goal']), axis=1)
        moved = np.flatnonzero(b[:, own, 2] > b[0, own, 2] + UP)
        resting = np.zeros(len(q), bool)
        if len(moved):
            for f in range(moved[0] + 10, len(q)):
                resting[f] = away[f] < 10 and np.abs(b[f - 6:f + 1, own] - b[f, own]).max() < .0005 and b[f, own, 2] < b[moved[0]:, own, 2].min() + .004
        near_hand = np.linalg.norm(h - b[:, own], axis=1) < .03
        waits = resting & near_hand & (jaw < jaw[max(moved[0] if len(moved) else 0, 0):].min() + .06 if len(moved) else False)
        run = best = 0
        for w in waits:
            run = run + 1 if w else 0
            best = max(best, run)
        dt = float(np.median(np.diff(t)))
        out['place'] = dict(lifted=bool(len(moved)), reached=bool(resting.any()), stood_shut_s=round(best * dt, 2), shut_at_end=bool(waits[-3:].all()), away_at_end_mm=round(float(away[-1]), 1))
    return out


if __name__ == '__main__':
    jobs = [(folder, r) for folder in sys.argv[1:] for r in map(json.loads, open(P / 'other-commands' / folder / 'attempts/attempts.jsonl')) if r['command'] != 'push']
    with Pool(6) as pool:
        rows = pool.map(look, jobs, chunksize=4)
    (Path(__file__).parent / 'shut-errors.json').write_text(json.dumps(rows))
    q = lambda x: np.percentile(x, [10, 25, 50, 75, 90]).round(1).tolist() if len(x) else None
    for command in ('grasp', 'place'):
        own = [r for r in rows if r['command'] == command]
        c = [dict(x, success=r['success']) for r in own for x in r['closings']]
        there = [x for x in c if x['piece_there']]
        print(f"\n{command}: {len(own)} plays, {len(c)} closings at the piece, {len(there)} with the piece where the planner took it")
        for name, some in (('holds', [x for x in there if x['holds']]), ('empty', [x for x in there if not x['holds'] and x['empty']]), ('not empty, not lifted', [x for x in there if not x['holds'] and not x['empty']])):
            print(f"  {name:22} {len(some):4} | higher than the planner, mm 10/25/50/75/90% {q([x['higher_mm'] for x in some])} | above the middle {q([x['above_middle_mm'] for x in some])} (planner {q([x['planner_above_middle_mm'] for x in some])}) | beside {q([x['beside_mm'] for x in some])} | over 5 mm too high {sum(x['higher_mm'] > 5 for x in some)}, over 5 mm too low {sum(x['higher_mm'] < -5 for x in some)}")
        print('  plays with 0/1/2/3/4+ empty closings', [sum(min(sum(x['empty'] and not x['holds'] for x in r['closings']), 4) == n for r in own) for n in range(5)], '| plays in which another piece rose in shut jaws', sum(any(x['other'] for x in r['closings']) for r in own), 'of them failed', sum(any(x['other'] for x in r['closings']) and not r['success'] for r in own))
    places = [r for r in rows if r['command'] == 'place']
    print('\nplaces', len(places), 'lifted', sum(r['place']['lifted'] for r in places), '| down within 10 mm of the goal', sum(r['place']['reached'] for r in places), '| of these: succeeded', sum(r['place']['reached'] and r['success'] for r in places), '| stood there with shut jaws over 1 s', sum(r['place']['stood_shut_s'] > 1 for r in places), 'over 2 s', sum(r['place']['stood_shut_s'] > 2 for r in places), '| still shut at the end', sum(r['place']['shut_at_end'] for r in places), 'seconds', q([r['place']['stood_shut_s'] for r in places if r['place']['reached']]))
