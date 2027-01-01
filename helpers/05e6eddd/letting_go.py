"""letting_go.py FOLDER [FROM_ROUND [FROM_STEP BEFORE_STEP]]   Every place whose piece was carried near its goal (30 mm): height and error at the moment the jaw opens (6 degrees over its grip) and 1 s later, when that was, and how the play ended. Read only; writes ret/letting-go-NAME.jsonl."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import returns
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

returns.begin()
arm = returns.tools['arm']
B = Path('/mnt/data/lego-planner-takeover')
D, F = B / 'data', Path(sys.argv[1])
first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rows, count = [], Counter()
for r in map(json.loads, (F / 'attempts.jsonl').read_text().splitlines()):
    if r['command'] != 'place' or r.get('round', 99) < first or len(sys.argv) > 3 and not int(sys.argv[3]) <= r.get('step', -1) < int(sys.argv[4]):
        continue
    t = load_trajectory(B / r['recordings'] / 'trajectories' / r['trajectory'], piles=D / 'piles', robots=D / 'robot')
    with np.load(F / 'motion' / (r['attempt'] + '.npz')) as m:
        T, Q, P = m['time_s'].astype(float), m['joint_positions_rad'].astype(float), m['body_poses_xyz_wxyz'][:, r['target']].astype(float)
    cloud = planner.surface_points(t.pile.part_bytes[r['target']])
    X = [cloud @ planner.rotation(p[3:]).T + p[:3] for p in P]
    off = np.array([np.linalg.norm(planner.box_centre(x)[:2] - r['goal']) for x in X]) * 1e3
    low = np.array([x[:, 2].min() - planner.TABLE_Z for x in X]) * 1e3
    jaw = np.degrees(Q[:, 5])
    S = np.array([arm.site(q)[:3] for q in Q])
    # held: the piece does not move as seen from the fingertip for 0.3 s while the fingertip does
    held = np.zeros(len(T), bool)
    R = P[:, :3] - S
    for k in range(9, len(T)):
        held[k] = np.linalg.norm(S[k] - S[k - 9]) > .004 and np.linalg.norm(np.linalg.norm(R[k]) - np.linalg.norm(R[k - 9])) < .0015 and np.linalg.norm(P[k, :3] - P[k - 9, :3]) > .003
    near = np.flatnonzero(held & (off < 30) & (low < 80))
    if not len(near):
        count['never carried to within 30 mm', bool(r['success'])] += 1
        continue
    k0 = int(near[0])
    grip = np.median(jaw[max(0, k0 - 10):k0 + 1])
    k = next((k for k in range(k0, len(T)) if jaw[k] > grip + 6), None)
    if k is None:
        count['time over in the hand', bool(r['success'])] += 1
        rows.append(dict(attempt=r['attempt'], success=r['success'], goal=float(np.hypot(*r['goal'])), near_s=float(T[k0]), open_s=None, low_end=float(low[-1]), off_end=float(off[-1])))
        continue
    later = min(k + 30, len(T) - 1)
    count['let go', bool(r['success'])] += 1
    rows.append(dict(attempt=r['attempt'], success=r['success'], goal=float(np.hypot(*r['goal'])), near_s=float(T[k0]), open_s=float(T[k]), low=float(low[k]), off=float(off[k]), low_1s=float(low[later]), off_1s=float(off[later]), off_end=float(off[-1]), low_end=float(low[-1]), moved_along=float((r['outcome'].get('measured') or {}).get('carried_along_mm', 0))))
name = F.parent.name if F.name == 'attempts' else F.parent.name + '-plays'
Path(f'/tmp/audit/ret/letting-go-{name}.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n')
for key, n in sorted(count.items()):
    print(key, n)
go = [r for r in rows if r['open_s'] is not None]
for ok in (True, False):
    for far in (False, True):
        g = [r for r in go if bool(r['success']) == ok and (r['goal'] >= .27) == far]
        if g:
            print('success' if ok else 'failed', 'goal beyond 27 cm' if far else 'nearer', len(g), 'let go; median/80%: height', np.round(np.percentile([r['low'] for r in g], [50, 80]), 1), 'error at opening', np.round(np.percentile([r['off'] for r in g], [50, 80]), 1), 'error 1 s later', np.round(np.percentile([r['off_1s'] for r in g], [50, 80]), 1))
bad = [r for r in go if not r['success']]
kind = Counter()
for r in bad:
    late = 'after 27 s, ' if r['open_s'] > 27 else ''
    if r['off_1s'] <= 8 and r['low_1s'] < 3:
        kind[late + 'lies at the goal 1 s later' + (', another piece carried along' if r['moved_along'] > 80 else '')] += 1
    elif r['off'] > 8:
        kind[late + 'opened beside the goal (error >8 mm), ' + ('under' if r['low'] < 3 else 'over') + ' 3 mm high'] += 1
    elif r['low'] >= 3:
        kind[late + 'opened over the goal, 3 mm or more high, ended off'] += 1
    else:
        kind[late + 'opened at the goal and low, shifted after'] += 1
for key, n in kind.most_common():
    print('  ', n, key)
