"""miss_why.py ATTEMPT...   Near misses: how far the told piece comes to lie from its goal and how high, whether other pieces were carried farther than 80 mm (the play server's limit), and what the server measured. Read only."""
import json
import sys
from pathlib import Path

import numpy as np

from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

B = Path('/mnt/data/lego-planner-takeover')
D, F = B / 'data', B / 'loop/plays'
for r in map(json.loads, (F / 'attempts.jsonl').read_text().splitlines()):
    if not r['attempt'].startswith(tuple(sys.argv[1:])):
        continue
    t = load_trajectory(B / r['recordings'] / 'trajectories' / r['trajectory'], piles=D / 'piles', robots=D / 'robot')
    with np.load(F / 'motion' / (r['attempt'] + '.npz')) as m:
        T, P = m['time_s'].astype(float), m['body_poses_xyz_wxyz'].astype(float)
    x = planner.surface_points(t.pile.part_bytes[r['target']]) @ planner.rotation(P[-1, r['target'], 3:]).T + P[-1, r['target'], :3]
    moved = np.linalg.norm(P[-1, :, :3] - P[0, :, :3], axis=1) * 1e3
    moved[r['target']] = 0
    o = r['outcome']
    print(r['attempt'][:12], r.get('far') or 'ordinary', '| end off', round(float(np.linalg.norm(planner.box_centre(x)[:2] - r['goal'])) * 1e3, 1), 'high', round((x[:, 2].min() - planner.TABLE_Z) * 1e3, 1), '| others moved', [(int(i), round(float(moved[i]))) for i in np.argsort(-moved)[:3]],
          '| server:', o.get('furthest'), 'lift', round(o['progress']['most_lift_mm'], 1), {k: round(v, 1) for k, v in (o.get('measured') or {}).items()})
