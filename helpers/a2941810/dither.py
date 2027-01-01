"""While the hand stands open at the piece in play: does it go anywhere, or back and forth? Each plan's own closing place is compared with that of the plan before. usage: dither.py FOLDER ..."""
import json, os, sys
from pathlib import Path
import numpy as np
from byheart import change, closes
import push_panel as p
P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'


def turned(a, b):
    p.hand(a); x, y = (np.asarray(p.robot.frames(j)[4][1]) for j in (a, b))
    return float(np.degrees(np.arccos(np.clip((np.trace(x.T @ y) - 1) / 2, -1, 1))))


for folder in sys.argv[1:]:
    step, net, path, jump, jturn, cos, order, seen = [], [], [], [], [], [], [], []
    for r in map(json.loads, open(P / folder / 'attempts/attempts.jsonl')):
        m, d = np.load(P / folder / 'attempts/motion' / f"{r['attempt']}.npz"), np.load(P / folder / 'attempts/decisions' / f"{r['attempt']}.npz")
        q, b, t, plans = np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float)[:, r['target'], :3], d['time_s'], d['plan_rad'].astype(float)
        up = np.flatnonzero(b[:, 2] > b[0, 2] + .015); end = up[0] if len(up) else len(q)
        run = []
        for i in range(len(t)):
            f = min(int(np.argmin(abs(m['time_s'] - t[i]))) if 'time_s' in m.files else int(round((t[i] - .5) * 30)), len(q) - 1)
            h = p.hand(q[f]) - b[f]
            if f < end and np.linalg.norm(h[:2]) < .03 and h[2] < .035 and q[f, 5] > -.05:
                c = min(closes(plans[i]), 49)
                run.append((i, p.hand(q[f]), q[f], plans[i][c], p.hand(plans[i][c]), p.hand(plans[i][15]) - p.hand(plans[i][0]), p.hand(plans[i][0]) - p.hand(q[f])))
        for one, two in zip(run, run[1:]):
            if two[0] == one[0] + 1:
                jump.append(1e3 * np.linalg.norm(two[4] - one[4])); jturn.append(turned(one[3], two[3]))
                step.append(1e3 * np.linalg.norm(two[1] - one[1])); order.append(1e3 * np.linalg.norm(one[5]))
                a, c_ = one[5], two[5]
                if np.linalg.norm(a) > .002 and np.linalg.norm(c_) > .002:
                    cos.append(a @ c_ / np.linalg.norm(a) / np.linalg.norm(c_))
        if len(run) >= 8:
            net.append(1e3 * np.linalg.norm(run[-1][1] - run[0][1])); path.append(1e3 * sum(np.linalg.norm(y[1] - x[1]) for x, y in zip(run, run[1:])))
    q_ = lambda x: np.percentile(x, [25, 50, 75]).round(1).tolist()
    print(f'{folder}: from plan to plan the place where it wants to close jumps mm {q_(jump)} deg {q_(jturn)} | ordered in 0.5 s mm {q_(order)}, done mm {q_(step)} | the next order in the same direction (cosine) {q_(cos)}, against it {np.mean(np.array(cos) < 0):.0%} | tries that stand 4 s or more {len(net)}: way in all mm {q_(path)}, net mm {q_(net)}')
