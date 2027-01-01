"""Place attempts that carried the piece near the goal: when it was set down, how far off, in which direction, and what the hand did after. CPU only."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/Users/matt/lego-robot-episodes/src')
from so101 import arm_planner as planner
from so101.arm_planner import rotation, surface_points
from so101.trajectory_data import load_trajectory
P, T = Path('/Users/matt/data/dockyard/lego-planner-takeover'), Path('/Volumes/App Storage/lego-robot-data/data/trajectories')
print('attempt ok | goal radius | held within 30 mm at s | set down at s, error then, along the radius / across | last error, along / across, lowest point | largest move after setting down | finger opening down/end | hand height above piece at end | left s')
for d in ('attempts-2', 'attempts-3'):
    for line in open(P / d / 'attempts.jsonl'):
        r = json.loads(line); o = r['outcome']; p = o.get('progress') or {}
        if r['command'] != 'place' or p.get('best_goal_error_mm', 999) > 30 or p.get('most_lift_mm', 0) < 10: continue
        t = load_trajectory(T / r['trajectory']); i = r['target']; goal = np.asarray(t.command['goal_xy'], float)
        z = np.load(P / d / 'motion' / f"{r['attempt']}.npz"); body, q, time, arm = z['body_poses_xyz_wxyz'][:, i], z['joint_positions_rad'], z['time_s'], z['arm_poses_xyz_wxyz']
        cloud = surface_points(t.pile.part_bytes[i]); pts = np.array([cloud @ rotation(b[3:]).T + b[:3] for b in body])
        low = pts[:, :, 2].min(1) - planner.TABLE_Z; mid = np.array([planner.box_centre(x) for x in pts])[:, :2]
        radial = goal / np.linalg.norm(goal); across = np.array([-radial[1], radial[0]])
        e = (mid - goal) * 1e3; err = np.linalg.norm(e, axis=1); split = lambda k: f'{e[k] @ radial:+.0f}/{e[k] @ across:+.0f}'
        up = np.flatnonzero(low > .005); down = int(up[-1]) + 1 if len(up) else 0; down = min(down, len(time) - 1)
        near = np.flatnonzero((low > .005) & (err < 30)); start = o['late_start']['time_s']
        print(d[-1], r['attempt'], int(r['success']), r['kind'][4:], f'| {np.linalg.norm(goal)*1e3:.0f} |', f'{time[near[0]]:.1f}-{time[near[-1]]:.1f}' if len(near) else '-',
              f'| {time[down]:.1f} {err[down]:.0f} ({split(down)}) | {err[-1]:.0f} ({split(-1)}) low {low[-1]*1e3:.1f} | {np.linalg.norm(mid[down:] - mid[down], axis=1).max()*1e3:.0f} | {np.degrees(q[down, 5]):.0f}/{np.degrees(q[-1, 5]):.0f} | {(arm[-1, 4, 2] - mid.shape[0]*0 - pts[-1][:, 2].max())*1e3:.0f} | {time[-1] - time[down]:.1f}', 'touching', o['now'].get('touching') if o.get('now') else '-', 'lifts', int(((low[1:] > .005) & (low[:-1] <= .005)).sum()))
