"""at_goal.py FOLDER [FROM_ROUND]   Failed places that had the piece at the goal (middle within 15 mm in the plane, lowest point under 12 mm over the table) for 0.3 s or more: what the hand does there. FOLDER holds attempts.jsonl, motion/, decisions/. Read only.

For each: when the piece first is there and for how long; how it then goes on (held or let go: jaw opened by 6 degrees or more); height; nearest fingertip; what the plans order for the jaw; how it ends."""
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
count, places, rows = Counter(), 0, []
for r in map(json.loads, (F / 'attempts.jsonl').read_text().splitlines()):
    if r['command'] != 'place' or r.get('round', 99) < first:
        continue
    places += 1
    if r['success']:
        count['success'] += 1
        continue
    t = load_trajectory(B / r['recordings'] / 'trajectories' / r['trajectory'], piles=D / 'piles', robots=D / 'robot')
    with np.load(F / 'motion' / (r['attempt'] + '.npz')) as m:
        T, Q, P = m['time_s'].astype(float), m['joint_positions_rad'].astype(float), m['body_poses_xyz_wxyz'][:, r['target']].astype(float)
    cloud = planner.surface_points(t.pile.part_bytes[r['target']])
    X = [cloud @ planner.rotation(p[3:]).T + p[:3] for p in P]
    off = np.array([np.linalg.norm(planner.box_centre(x)[:2] - r['goal']) for x in X]) * 1e3
    low = np.array([x[:, 2].min() - planner.TABLE_Z for x in X]) * 1e3
    S = np.array([arm.site(q)[:3] for q in Q])
    tip = np.array([np.linalg.norm(x - s, axis=1).min() for x, s in zip(X, S)]) * 1e3
    jaw = np.degrees(Q[:, 5])
    at = (off < 15) & (low < 12)
    run = next((k for k in range(1, len(at) - 9) if at[k:k + 9].all()), None)
    moved = np.linalg.norm(P[-1, :2] - P[0, :2]) > .02
    if run is None or not moved:
        count['never at the goal'] += 1
        continue
    with np.load(F / 'decisions' / (r['attempt'] + '.npz')) as d:
        asked, plans = d['time_s'].astype(float), d['plan_rad'].astype(float)
    there = np.flatnonzero(at[run:]) + run
    grip = np.median(jaw[max(0, run - 15):run + 1])
    opened = next((k for k in range(run, len(T)) if jaw[k] > grip + 6), None)
    stay = T[there[-1]] - T[run]
    wants = [round(float(np.degrees(p[:, 5].max()) - grip)) for a, p in zip(asked, plans) if T[run] <= a <= T[run] + 4]
    speed = np.linalg.norm(S[min(run + 30, len(S) - 1)] - S[run]) * 1e3
    final = at[-1]
    if opened is None:
        what = 'holds it to the end'
    elif tip[opened:].max() < 20:
        what = 'opens, does not leave'
    elif final:
        what = 'opens and leaves, lies there'
    else:
        what = 'opens or moves on, piece ends elsewhere'
    count[what] += 1
    rows.append((what, r['attempt'], r.get('start'), 'goal', round(float(np.hypot(*r['goal'])) * 1e3), 'there from', round(T[run], 1), 'for', round(stay, 1), 's; low', round(low[run], 1), '->', round(float(np.median(low[there])), 1), 'off', round(float(off[run]), 1), '->', round(float(off[-1]), 1), '| opens after', None if opened is None else round(T[opened] - T[run], 1), 's, jaw grip', round(grip), 'most', round(jaw[run:].max()), '| plans open by', wants[:8], '| hand moves in 1 s', round(speed), 'mm; tip at end', round(tip[-1]), 'of', round(T[-1], 1), 's |', r['outcome'].get('failure'), {k: round(v, 1) for k, v in (r['outcome'].get('measured') or {}).items() if k in ('goal_error_mm', 'height_mm', 'carried_along_mm')}))
print(places, 'places', dict(count))
for row in sorted(rows, key=lambda r: r[0]):
    print(*row)
