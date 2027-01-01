"""On late and beside starts of the 106: jaw opening when the hand first comes within 12 mm of the grasp height, against the recording's; and the three ways of closing too high. usage: jaws_down.py SET ..."""
import json, os, sys
from collections import Counter
from pathlib import Path
W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src', str(W)]
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory
def closing(jaw):
    f = np.flatnonzero(jaw < np.maximum.accumulate(jaw) - np.radians(5)); return int(f[0]) if len(f) else None
for name in sys.argv[1:]:
    G, C, P = {}, Counter(), {}
    for row in map(json.loads, (W / 'validation' / name / 'attempts.jsonl').read_text().splitlines()):
        if 'whole' in row['kind']: continue
        t = load_trajectory(Path(os.environ['LEGO_ROOT']) / 'data/trajectories' / row['trajectory']); robot = robot_of(t)
        m = np.load(W / 'validation' / name / 'motion' / f"{row['attempt']}.npz"); there, asked = t['tick_joint_positions_rad'], t['requested_joint_targets_rad']
        close = int(np.flatnonzero(np.asarray(t['tick_phase']).astype(str) == 'close')[0]); spot = robot.hand(there[close])
        q, r, start = m['tick_joint_positions_rad'], m['requested_joint_targets_rad'], int(row['outcome']['late_start']['tick'])
        ks = np.arange(start, len(r), 10); h = np.array([robot.hand(q[k]) for k in ks]); w = np.array([robot.hand(r[k]) for k in ks]); near = np.flatnonzero(np.linalg.norm(h - spot, axis=1) < .04)
        s = closing(r[ks[near[0]]:, 5]) if len(near) else None
        if s is None: continue
        s = min(int(np.searchsorted(ks, ks[near[0]] + s)), len(ks) - 1); z, a = (h[:, 2] - spot[2]) * 1e3, (w[:, 2] - spot[2]) * 1e3; b = slice(near[0], s + 1)
        low = np.flatnonzero(z[b] < 12); k = near[0] + (int(low[0]) if len(low) else int(z[b].argmin()))
        g = 'works' if row['success'] else 'fails, not high'
        if not row['success'] and z[s] > 4:
            g = 'too high'; why = 'went down, came up again' if z[b].min() < 1 and a[s] > 2 else 'blocked: told below 0, stays above 3.5' if min(a[b].min(), a[s]) < -1 else 'planned too high'; C[why] += 1; P.setdefault(why, []).append(row['start'][:9])
        G.setdefault(g, []).append((np.degrees(q[ks[k], 5] - there[close, 5]), np.degrees(q[ks[k], 5]), np.linalg.norm(h[k, :2] - spot[:2]) * 1e3, a[b].min()))
    print('==', name, dict(C), P)
    for g, v in G.items():
        v = np.array(v); print(f'  {g:16} {len(v):3} | jaws on the way down against the recording: median {np.median(v[:, 0]):+.1f} deg, 2 or more narrower in {np.mean(v[:, 0] < -2):.0%} | side there {np.median(v[:, 2]):.1f} mm | lowest told {np.median(v[:, 3]):+.1f} mm (recording -2.6)')
