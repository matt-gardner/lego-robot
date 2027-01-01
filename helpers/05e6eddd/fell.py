"""fell.py OUT   Loop places in which the lifted piece fell on the way (over 30 mm from its goal): the moment half a second after it lies still again. Writes OUT/<attempt>/at.json for lego-goalturn's continue_commands.py --attempts --at. Only piles that may be taught, pieces with under 4 answers, failed plays; nothing within a second of a moment that was answered already."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import barred_piles
import returns
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

returns.begin()
arm = returns.tools['arm']
B = Path('/mnt/data/lego-planner-takeover')
D, L, out = B / 'data', B / 'loop', Path(sys.argv[1])
never, count = barred_piles.never(), Counter()
lines = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
gone = {row.get('trajectory') for path in L.glob('withdrawn*.jsonl') for row in lines(path)}
answers, done = Counter(), {}
for path in L.glob('answered*.jsonl'):
    for row in lines(path):
        if row['trajectory'] not in gone:
            answers[row['trajectory'].split('/')[0], row.get('target')] += 1
for path in (B / 'other-commands/loop-held-work').glob('*/*/at.json'):
    for name, moments in json.loads(path.read_text()).items():
        done.setdefault(name, []).extend(moment[0] for moment in moments)
for r in lines(L / 'plays/attempts.jsonl'):
    pile = r['trajectory'].split('/')[0]
    if r['command'] != 'place' or r['success'] or pile in never or answers[pile, r['target']] >= 4:
        continue
    t = load_trajectory(B / r['recordings'] / 'trajectories' / r['trajectory'], piles=D / 'piles', robots=D / 'robot')
    with np.load(L / 'plays/motion' / (r['attempt'] + '.npz')) as m:
        T, Q, P = m['time_s'].astype(float), m['joint_positions_rad'].astype(float), m['body_poses_xyz_wxyz'][:, r['target']].astype(float)
    cloud = planner.surface_points(t.pile.part_bytes[r['target']])
    X = [cloud @ planner.rotation(p[3:]).T + p[:3] for p in P]
    near = np.array([np.linalg.norm(x - arm.site(q)[:3], axis=1).min() for x, q in zip(X, Q)])
    z = P[:, 2]
    still = np.array([np.linalg.norm(P[min(k + 9, len(P) - 1), :3] - P[k, :3]) < .001 for k in range(len(P))])
    for k in range(15, len(z) - 45):
        fell = z[k - 12:k].max() - z[k]  # Within 0.4 s: a hand that puts it down is slower.
        if fell > .020 and still[k] and near[k] > .010 and near[max(k - 15, 0):k].min() < .012:
            off = np.linalg.norm(planner.box_centre(X[k])[:2] - r['goal'])
            when = float(T[k]) + .5
            if off < .030:
                count['near its goal'] += 1
            elif any(abs(when - other) < 1. for other in done.get(r['attempt'], [])):
                count['answered already'] += 1
            else:
                folder = out / r['attempt']
                folder.mkdir(parents=True, exist_ok=True)
                (folder / 'at.json').write_text(json.dumps({r['attempt']: [[round(when, 3), 'fell on the way']]}))
                count['written'] += 1
                print(r['attempt'], pile, r['target'], 'at', round(when, 1), 's fell', round(fell * 1e3), 'mm,', round(off * 1e3), 'mm from the goal')
            break
    else:
        count['did not fall so'] += 1
print(dict(count))
