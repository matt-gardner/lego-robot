"""placed_why.py ATTEMPT...   Near misses whose lift the server counted: height over the table, error, creep and the server's own last state while the piece lies at its goal. Read only."""
import json, sys
from pathlib import Path
import numpy as np
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
B = Path('/mnt/data/lego-planner-takeover'); D, F = B / 'data', B / 'loop/plays'
for r in map(json.loads, (F / 'attempts.jsonl').read_text().splitlines()):
    if not r['attempt'].startswith(tuple(sys.argv[1:])): continue
    t = load_trajectory(B / r['recordings'] / 'trajectories' / r['trajectory'], piles=D / 'piles', robots=D / 'robot')
    c = planner.surface_points(t.pile.part_bytes[r['target']]); m = np.load(F / 'motion' / (r['attempt'] + '.npz')); P = m['body_poses_xyz_wxyz'][:, r['target']].astype(float)
    X = [c @ planner.rotation(p[3:]).T + p[:3] for p in P]; h = np.array([x[:, 2].min() - planner.TABLE_Z for x in X]) * 1e3; off = np.array([np.linalg.norm(planner.box_centre(x)[:2] - r['goal']) for x in X]) * 1e3
    at = np.flatnonzero((off <= 8) & (h < 3)); T = m['time_s']
    o = r['outcome']
    print(r['attempt'][:12], 'at goal', round(float(T[at[0]]), 1), '-', round(float(T[at[-1]]), 1), 'of', round(float(T[-1]), 1), 's; height mm min/median/max', h[at].min().round(2), np.median(h[at]).round(2), h[at].max().round(2), '| server best/final error', round(o['progress']['best_goal_error_mm'], 1), round(o['progress']['final_goal_error_mm'], 1), '| moved per s at goal mm', np.round(np.linalg.norm(P[at[-1], :3] - P[at[len(at) // 2], :3]) * 1e3, 2), '| now', o.get('now'), '| measured', o.get('measured'))
