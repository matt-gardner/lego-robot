# How much of the horizontal gap do our planner's recordings close within a plan? Same distances and heights as the picked decisions.
import json, os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/Users/matt/lego-robot-corrections/src'); np.seterr(all='ignore')
from so101.off_path import robot_of; from so101.trajectory_data import load_trajectory; from so101.sft_view import SftView, current
D = Path(os.environ['LEGO_ROOT'])/'data'; v = SftView(D/'sft/revisions'/current(D/'sft')); names = sorted(r['trajectory'] for r in v.report['recordings'].values() if r['command'] == 'grasp')[::14]; rows = []
for name in names:
    t = load_trajectory(D/'trajectories'/name); g = robot_of(t); k = t.command['target_index']; p = t['body_poses_xyz_wxyz'][:, k, :3]; ph = t['phase']; close = int(np.flatnonzero(ph == 'close')[0]) if (ph == 'close').any() else None
    if close is None: continue
    q = t['requested_joint_targets_rad'][np.minimum(t.observation_ticks, len(t['requested_joint_targets_rad']) - 1)]; h = np.array([g.hand(a) for a in t['joint_positions_rad'][:close + 1]]); T = np.array([g.hand(a) for a in q[:close + 1]])
    for i in range(15, close - 5, 5):
        gap = np.linalg.norm(p[i, :2] - h[i, :2]) * 1e3; left = [np.linalg.norm(p[i, :2] - T[min(i + n, close), :2]) * 1e3 for n in (15, 49)]; rows.append((gap, (h[i, 2] - p[i, 2]) * 1e3, 1 - left[0] / gap, 1 - left[1] / gap, (close - i) / 30, np.linalg.norm(h[min(i + 30, close)] - h[i]) * 1e3))
a = np.array(rows); json.dump(rows, open('follow_box/reference.json', 'w'))
for lo, hi in ((20, 30), (30, 45), (45, 70)):
    for b, c in ((-10, 30), (30, 60), (60, 120)):
        s = a[(a[:, 0] >= lo) & (a[:, 0] < hi) & (a[:, 1] >= b) & (a[:, 1] < c)]
        if len(s) > 15: print(f'gap {lo}-{hi} mm, height {b}-{c} mm: n {len(s)}, of the gap closed by row 16 {np.median(s[:, 2]):.0%}, by row 50 {np.median(s[:, 3]):.0%} ({np.percentile(s[:, 3], 10):.0%}-{np.percentile(s[:, 3], 90):.0%}); {np.median(s[:, 4]):.1f} s before the close; moves {np.median(s[:, 5]):.0f} mm in the next second')
