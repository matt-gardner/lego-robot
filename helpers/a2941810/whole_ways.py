"""How the 22 whole grasps go: when the hand arrives, waits, turns and closes, against the recording's grasp. A diagnosis, no score.
usage: whole_ways.py SET ...      sets below validation/. Distances in mm between the places between the jaws; roll compared by half turns, since the jaws may close from either side."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

W = Path(__file__).parent
import numpy as np
import quick
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

ROOT, measure = Path(os.environ['LEGO_ROOT']) / 'data/trajectories', quick.Quick()


def closings(jaw):
    """Ticks at which the ordered jaw has gone 5 degrees narrower than it was, each time it opens again counting anew."""
    found, widest, shut = [], jaw[0], False
    for k, a in enumerate(jaw):
        if shut:
            if a > lowest + np.radians(5):
                shut, widest = False, a
            lowest = min(lowest, a)
        elif a < widest - np.radians(5):
            found.append(k)
            shut, lowest = True, a
        widest = max(widest, a)
    return found


tables = {}
for name in sys.argv[1:]:
    rows = tables[name] = {}
    for row in map(json.loads, (W / 'validation' / name / 'attempts.jsonl').read_text().splitlines()):
        if row['kind'] != 'grasp whole':
            continue
        t = load_trajectory(ROOT / row['trajectory'])
        robot, dt = robot_of(t), t.doc['control_dt_s']
        m, d = (np.load(W / 'validation' / name / part / f"{row['attempt']}.npz") for part in ('motion', 'decisions'))
        close = int(np.flatnonzero(np.asarray(t['tick_phase']).astype(str) == 'close')[0])
        spot, roll = robot.hand(t['tick_joint_positions_rad'][close]), t['tick_joint_positions_rad'][close][4]
        q, asked, start = m['tick_joint_positions_rad'], m['requested_joint_targets_rad'], int(row['outcome']['late_start']['tick'])
        hands = np.array([robot.hand(x) for x in q[start::25]])
        off = np.linalg.norm(hands - spot, axis=1) * 1e3
        near = np.flatnonzero(off < 40)
        shuts = [k for k in closings(asked[start:, 5])]
        wrong = lambda x: float(abs((np.degrees(x - roll) + 90) % 180 - 90))
        first = shuts[0] + start if shuts else None
        side = None if first is None else (robot.hand(q[first]) - spot) * 1e3
        first_row, way, drop, turn = measure(d['plan_rad'], d['applied_before_rad'])
        does = Counter(map(str, quick.kind(first_row, way, drop, turn)))
        rows[row['start'][:9], row['seed']] = dict(ok=bool(row['success']), arrives=round(near[0] * 25 * dt, 1) if len(near) else None, planner=round((close - start) * dt, 1), shuts=len(shuts), first=None if first is None else round((first - start) * dt, 1),
                                                   side=None if side is None else round(float(np.linalg.norm(side[:2])), 1), high=None if side is None else round(float(side[2]), 1), roll=None if first is None else round(wrong(q[first][4])), nearest=round(float(off.min()), 1), end_off=round(float(off[-1]), 1), waits=does['waits'], decisions=len(d['plan_rad']), lift=round(row['outcome']['progress']['most_lift_mm'], 1))
for key in sorted(next(iter(tables.values()))):
    if all(key in rows and rows[key]['ok'] for rows in tables.values()):
        continue
    print(key)
    for name, rows in tables.items():
        r = rows.get(key)
        if r:
            print(f"  {name:16} {'ok  ' if r['ok'] else 'FAIL'} arrives {r['arrives']} s, planner closes {r['planner']} | closes {r['shuts']}x, first at {r['first']} s: side {r['side']} high {r['high']} mm roll off {r['roll']} | nearest {r['nearest']} end {r['end_off']} | waits {r['waits']}/{r['decisions']} | lift {r['lift']}")
for name, rows in tables.items():
    print('==', name)
    for ok in (True, False):
        some = [r for r in rows.values() if r['ok'] == ok]
        mid = lambda k: round(float(np.median([r[k] for r in some if r[k] is not None] or [np.nan])), 1)
        print('  works' if ok else '  fails', len(some), {k: mid(k) for k in ('arrives', 'first', 'side', 'high', 'roll', 'nearest', 'shuts', 'waits')})
    print('  all, first closing: side under 8 mm', sum(r['side'] is not None and r['side'] < 8 for r in rows.values()), '| roll off over 20 degrees', sum(r['roll'] is not None and r['roll'] > 20 for r in rows.values()), '| high over 6 mm', sum(r['high'] is not None and r['high'] > 6 for r in rows.values()))
