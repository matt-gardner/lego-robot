"""1. The end poses of tonight's model's blocked grasps, for a collision check. 2. Do the corrections teach "up from a blocked position"? usage: blocked_taught.py OUT.json SET ...

Blocked at the decision: jaws not yet closing, hand within 40 mm of the later grasp, told 4 mm or more below where it is, and standing still over the last 0.1 s.
Up: it then rises 4 mm or more before the jaws close."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src', str(W)]
import numpy as np

from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

ROOT = Path(os.environ['LEGO_ROOT']) / 'data'
poses = []
for row in map(json.loads, (W / 'validation/exactg-exact/attempts.jsonl').read_text().splitlines()):
    if 'whole' in row['kind'] or row['success']:
        continue
    t = load_trajectory(ROOT / 'trajectories' / row['trajectory'])
    robot, m = robot_of(t), np.load(W / 'validation/exactg-exact/motion' / f"{row['attempt']}.npz")
    close = int(np.flatnonzero(np.asarray(t['tick_phase']).astype(str) == 'close')[0])
    spot, q, r = robot.hand(t['tick_joint_positions_rad'][close]), m['tick_joint_positions_rad'], m['requested_joint_targets_rad']
    ks = np.arange(int(row['outcome']['late_start']['tick']) + 50, len(r), 10)
    z, a = (np.array([robot.hand(x[k])[2] for k in ks]) * 1e3 - spot[2] * 1e3 for x in (q, r))
    still = np.array([abs(robot.hand(q[k])[2] - robot.hand(q[k - 50])[2]) * 1e3 < .5 for k in ks])
    pressed = np.flatnonzero(still & (z - a > 4) & (z > 3) & (z < 12) & (a < 0))
    if len(pressed) < 3:
        continue
    k = int(ks[pressed[len(pressed) // 2]])
    i = int(abs(m['time_s'] - k * t.doc['control_dt_s']).argmin())
    poses.append(dict(start=row['start'], attempt=row['attempt'], pile=row['pile'], trajectory=row['trajectory'], target=row['target'], tick=k, time_s=k * t.doc['control_dt_s'], pressed_s=len(pressed) * .02, joints_reached_rad=q[k].tolist(), joints_told_rad=r[k].tolist(),
                      above_grasp_mm=float(z[pressed[len(pressed) // 2]]), told_mm=float(a[pressed[len(pressed) // 2]]), hand_m=robot.hand(q[k]).tolist(), planner_grasp_joints_rad=t['tick_joint_positions_rad'][close].tolist(), body_poses_xyz_wxyz=m['body_poses_xyz_wxyz'][i].tolist()))
Path(sys.argv[1]).write_text(json.dumps(poses))
print(len(poses), 'blocked poses:', *(f"{p['start']} told {p['told_mm']:.1f} is {p['above_grasp_mm']:.1f} for {p['pressed_s']:.1f} s" for p in poses), sep='\n  ')

for name in sys.argv[2:]:
    s = ROOT / 'corrections' / name
    view = json.loads((s / 'sft/revisions' / json.loads((s / 'sft/CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
    count, examples, by = Counter(), [], Counter()
    for rid, row in view['recordings'].items():
        if row['command'] != 'grasp':
            continue
        t = load_trajectory(s / 'trajectories' / row['trajectory'])
        robot, d = robot_of(t), int(t.doc['correction']['decision_tick'])
        phase, q, r = np.asarray(t['tick_phase']).astype(str), t['tick_joint_positions_rad'], t['requested_joint_targets_rad']
        closes = np.flatnonzero(phase[d:] == 'close')
        count['all'] += 1
        if not len(closes) or d < 60:
            count['no closing after it, or too early'] += 1
            continue
        c = d + int(closes[0])
        here, goal = robot.hand(q[d]), robot.hand(q[c])
        if np.linalg.norm(here - goal) > .04:
            continue
        count['decision within 40 mm of the grasp'] += 1
        if (here[2] - robot.hand(r[d - 1])[2]) * 1e3 < 4 or abs(here[2] - robot.hand(q[d - 50])[2]) * 1e3 > .5:
            continue
        count['blocked there'] += 1
        rise = (max(robot.hand(q[k])[2] for k in range(d, c, 10)) - here[2]) * 1e3 if c > d else 0
        up = 'and goes up 4 mm or more' if rise >= 4 else 'and does not go up'
        count['blocked ' + up] += 1
        by[(up, 'above the grasp by 3 mm or more' if (here - goal)[2] > .003 else 'at grasp height', view['corrections'][rid]['moment'])] += 1
    print('==', name, dict(count))
    for k, v in by.most_common():
        print('  ', v, *k, sep=' | ')
