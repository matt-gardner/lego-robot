"""The attempts of the 106 that close 4 mm or more too high: was the hand blocked on its way down, by what, and how wide were its jaws? usage: blocked.py SET"""
import json
import os
from pathlib import Path
import sys

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src', str(W)]
import numpy as np

from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory
from too_high import closing

ROOT, name = Path(os.environ['LEGO_ROOT']) / 'data/trajectories', sys.argv[1]
print('all heights in mm above the grasp; gap = reached minus told, 2-3 in free motion')
sums = {}
for row in map(json.loads, (W / 'validation' / name / 'attempts.jsonl').read_text().splitlines()):
    if row['command'] != 'grasp' or 'whole' in row['kind']:
        continue
    t = load_trajectory(ROOT / row['trajectory'])
    robot, dt = robot_of(t), t.doc['control_dt_s']
    m = np.load(W / 'validation' / name / 'motion' / f"{row['attempt']}.npz")
    close = int(np.flatnonzero(np.asarray(t['tick_phase']).astype(str) == 'close')[0])
    there = t['tick_joint_positions_rad']
    spot, open_ = robot.hand(there[close]), np.degrees(there[close, 5])
    q, r, start = m['tick_joint_positions_rad'], m['requested_joint_targets_rad'], int(row['outcome']['late_start']['tick'])
    ks = np.arange(start, len(r), 10)
    hands, told = np.array([robot.hand(q[k]) for k in ks]), np.array([robot.hand(r[k]) for k in ks])
    near = np.flatnonzero(np.linalg.norm(hands - spot, axis=1) < .04)
    shut = closing(r[ks[near[0]]:, 5]) if len(near) else None
    if shut is None:
        continue
    shut = int(np.searchsorted(ks, ks[near[0]] + shut))
    high, want = (hands[:, 2] - spot[2]) * 1e3, (told[:, 2] - spot[2]) * 1e3
    before = slice(near[0], min(shut + 1, len(ks)))
    gap = (high - want)[before]
    worst = int(gap.argmax())
    at = min(shut, len(ks) - 1)
    piece = m['body_poses_xyz_wxyz'][:, row['target'], :3]
    i = int(abs(m['time_s'] - ks[at] * dt).argmin()); s0 = int(abs(m['time_s'] - start * dt).argmin())
    g = 'works' if row['success'] else 'too high' if high[at] > 4 else 'fails, not high'
    sums.setdefault(g, []).append((gap.max(), want[before].min(), high[before].min(), np.degrees(q[ks[at], 5]) - open_, np.degrees(q[ks[before.start:before.stop], 5]).min() - open_, np.linalg.norm(hands[at, :2] - spot[:2]) * 1e3))
    if g == 'too high':
        print(f"{row['start'][:9]} {row['start'][-16:]:16} largest gap {gap.max():5.1f} | lowest told {want[before].min():5.1f}, lowest reached {high[before].min():5.1f} | at closing told {want[at]:5.1f} reached {high[at]:5.1f} | jaws at the lowest {np.degrees(q[ks[before.start + int(high[before].argmin())], 5]):5.1f}, recording {open_:5.1f} deg | side {np.linalg.norm(hands[at, :2] - spot[:2]) * 1e3:4.1f} | piece moved {np.linalg.norm(piece[i] - piece[s0]) * 1e3:4.1f} | touched {row['outcome']['progress']['touched_target_ticks']}")
for g, v in sums.items():
    v = np.array(v)
    print(f"{g:16} {len(v):3} | largest gap: median {np.median(v[:, 0]):.1f}, over 5 mm in {np.mean(v[:, 0] > 5):.0%} | lowest told {np.median(v[:, 1]):.1f} | lowest reached {np.median(v[:, 2]):.1f} | jaws against the recording {np.median(v[:, 3]):+.1f} deg, narrowest before closing {np.median(v[:, 4]):+.1f} | side {np.median(v[:, 5]):.1f}")
