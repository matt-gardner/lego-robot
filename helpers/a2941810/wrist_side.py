"""Which way round is the wrist when the jaws first shut at the piece? (Matt, Dec 31: 180 degrees of wrist; asked by the coordinator for every test)
Error against the planner's own grasp of the piece in the start's recording, the half-turn twin counted as equal; only while the piece still lies where the planner took it. Other good grasps of the piece are not known here, so "askew" is an upper limit.
CPU. usage: wrist_side.py FOLDER ..."""
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'


def pose(q):
    import push_panel as p
    if p.robot is None:
        p.hand(np.zeros(6))  # Opens it.
    return np.asarray(p.robot.frames(np.asarray(q, float))[4][1])


def beside(a, b):
    """Smallest turn in degrees between two hands, one of them also turned by half a turn about the wrist's own axis."""
    turned = np.array(b, float)
    return min(np.degrees((Rotation.from_matrix(a.T @ x)).magnitude()) for x in (b, turned @ HALF))


def half():
    """Half a turn of the wrist joint in the hand's own frame."""
    q = np.zeros(6)
    r = q.copy()
    r[4] = np.pi
    return pose(q).T @ pose(r)


HALF = half()


def look(job):
    from push_panel import hand
    from so101.trajectory_data import load_trajectory
    folder, r = job
    base = Path(folder) if Path(folder).is_absolute() else P / folder / 'attempts'
    m, d = (np.load(base / k / f"{r['attempt']}.npz") for k in ('motion', 'decisions'))
    t, q, b = (np.asarray(m[k], float) for k in ('time_s', 'joint_positions_rad', 'body_poses_xyz_wxyz'))
    first = max(int(np.searchsorted(t, float(d['time_s'][0]) - 1e-6)), 0)
    q, own = q[first:], b[first:, r['target'], :3]
    s = load_trajectory(P / 'rl-starts-1/data/trajectories' / r['trajectory'])
    Q, piece = np.asarray(s['joint_positions_rad'], float), np.asarray(s['body_poses_xyz_wxyz'], float)[:, r['target'], :3]
    up = np.flatnonzero(piece[:, 2] > piece[0, 2] + .012)
    f, begin, jaw = 1, None, q[:, 5]
    while f < len(q) - 1:
        if jaw[f] < jaw[f - 1] - .003:
            low = f - 1
            while f < len(q) - 1 and jaw[f + 1] < jaw[f] - .001:
                f += 1
            h = hand(q[low])
            if jaw[low] - jaw[f] > .1 and np.linalg.norm(own[low, :2] - h[:2]) < .05 and abs(own[low, 2] - h[2]) < .06:
                begin = low
                break
        f += 1
    out = dict(attempt=r['attempt'], start=r['start'], command=r['command'], success=bool(r['success']), any='any' in r['start'], matt='matt' in r['start'], shut=begin is not None)
    if begin is None:
        return out
    out['turned'] = abs(float(np.degrees(q[begin, 4] - q[0, 4])))
    if len(up) and up[0] > 3 and np.linalg.norm(own[begin] - piece[0]) < .008:
        e = up[0]
        while e > 1 and piece[e - 1, 2] > piece[0, 2] + .002:
            e -= 1
        out.update(off=float(beside(pose(q[begin]), pose(Q[e]))), planner_turned=abs(float(np.degrees(Q[e, 4] - q[0, 4]))))
    return out


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        with Pool(4) as pool:
            rows = pool.map(look, [(folder, r) for r in map(json.loads, open(P / folder / 'attempts/attempts.jsonl')) if r['command'] in ('grasp', 'place')], chunksize=4)
        Path(f'wrist-{folder}.json').write_text(json.dumps(rows))
        print(f'\n== {folder}: wrist at the first closing at the piece')
        of = lambda x: f"{sum(r['success'] for r in x)}/{len(x)}" + (f" ({np.mean([r['success'] for r in x]):.0%})" if x else '')
        for name, own in (('from rest', [r for r in rows if not r['any'] and not r['matt']]), ('any pose', [r for r in rows if r['any']])):
            shut, known = [r for r in own if r['shut']], [r for r in own if 'off' in r]
            if not known:
                continue
            off = np.array([r['off'] for r in known])
            print(f"{name}: {len(own)} plays, {len(shut)} shut at the piece | succeeded with the wrist turned under 90 {of([r for r in shut if r['turned'] < 90])}, over 90 {of([r for r in shut if r['turned'] >= 90])}"
                  f"\n   against the planner's grasp or its half-turn twin ({len(known)} with the piece still in place): median {np.median(off):.0f} deg, over 30 askew {np.mean(off > 30):.0%} | succeeded: within 15 {of([r for r in known if r['off'] <= 15])}, 15-30 {of([r for r in known if 15 < r['off'] <= 30])}, over 30 {of([r for r in known if r['off'] > 30])}"
                  f"\n   planner itself turned under 90: {of([r for r in known if r['planner_turned'] < 90])}, askew {np.mean([r['off'] > 30 for r in known if r['planner_turned'] < 90]):.0%}; over 90: {of([r for r in known if r['planner_turned'] >= 90])}, askew {np.mean([r['off'] > 30 for r in known if r['planner_turned'] >= 90]):.0%}")
