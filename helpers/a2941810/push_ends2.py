"""How far off the goal failed pushes end, and where the hand is then. Training piles. usage: push_ends2.py FOLDER ..."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from push_panel import hand

for name in sys.argv[1:]:
    out = Path(os.environ['LEGO_PLANNER']) / 'other-commands' / name / 'attempts'
    rows = [r for r in map(json.loads, (out / 'attempts.jsonl').read_text().splitlines()) if r['command'] == 'push' and not r['success']]
    found = []
    for r in rows:
        with np.load(out / 'motion' / f"{r['attempt']}.npz", allow_pickle=True) as m:
            piece, joints, times = m['body_poses_xyz_wxyz'][:, r['target'], :3], m['joint_positions_rad'], m['time_s']
        away = np.array([np.linalg.norm(hand(j) - b) for j, b in zip(joints, piece)])
        p = r['outcome']['progress']
        last = np.flatnonzero(np.linalg.norm(piece[:, :2] - piece[-1, :2], axis=1) > .001)
        still = float(times[-1] - times[last[-1]]) if len(last) else float(times[-1] - times[0])
        found.append((p.get('final_goal_error_mm', np.nan), p.get('best_goal_error_mm', np.nan), p.get('moved_mm', np.nan), 100 * away[-1], still))
    f = np.array(found, float)
    moved = f[:, 2] >= 10
    print(name, len(f), 'failed pushes | moved the piece 10 mm or more:', int(moved.sum()), '| end off the goal, mm 10/50/90%', np.nanpercentile(f[:, 0], [10, 50, 90]).round(1), '| ends 8-15 mm off', int(((f[:, 0] > 8) & (f[:, 0] <= 15)).sum()), ', 15-30', int(((f[:, 0] > 15) & (f[:, 0] <= 30)).sum()), ', over 30', int((f[:, 0] > 30).sum()), '| was within 8 mm once', int((f[:, 1] <= 8).sum()))
    print('   hand from the piece at the end, cm', np.percentile(f[:, 3], [10, 50, 90]).round(1), '| gone (12 cm or more)', int((f[:, 3] >= 12).sum()), '| moved, short and hand gone', int((moved & (f[:, 3] >= 12)).sum()), '| piece still for the last s', np.percentile(f[:, 4], [10, 50, 90]).round(1))
