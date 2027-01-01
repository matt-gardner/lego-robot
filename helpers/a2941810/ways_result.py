"""The ways of play side by side: success, seconds at the piece before a lift, other pieces moved. usage: ways_result.py FOLDER ... (the first is what the others are compared with, task by task)"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from push_panel import hand

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'


def one(folder, r):
    m = np.load(P / folder / 'attempts/motion' / f"{r['attempt']}.npz")
    joints, bodies = np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float)[:, :, :3]
    piece, point = bodies[:, r['target']], np.array([hand(j) for j in joints])
    lifted = np.flatnonzero(piece[:, 2] > piece[0, 2] + .015)
    end = lifted[0] if len(lifted) else len(joints)
    near = (np.linalg.norm((point - piece)[:end, :2], axis=1) < .03) & ((point - piece)[:end, 2] < .035)
    others = np.delete(np.linalg.norm(bodies[-1, :, :2] - bodies[0, :, :2], axis=1), r['target'])
    return dict(success=bool(r['success']), near=near.sum() / 30, lifted=bool(len(lifted)), moved=1000 * float(others.max(initial=0)), own=1000 * float(np.linalg.norm(piece[end - 1, :2] - piece[0, :2])), length=len(joints) / 30)


first = None
for folder in sys.argv[1:]:
    file = P / folder / 'attempts/attempts.jsonl'
    if not file.exists():
        continue
    rows = {r['start']: one(folder, r) for r in map(json.loads, file.read_text().splitlines()) if r['success'] is not None}
    of = list(rows.values())
    line = f"{folder}: {sum(r['success'] for r in of)} of {len(of)} | lifted {sum(r['lifted'] for r in of)} | stands at the piece over 8 s {sum(r['near'] > 8 for r in of)}, median {np.median([r['near'] for r in of]):.1f} s | own piece pushed over 10 mm before a lift {sum(r['own'] > 10 for r in of)} | another moved over 10 mm {sum(r['moved'] > 10 for r in of)}, over 30 mm {sum(r['moved'] > 30 for r in of)}"
    if first is None:
        first = rows
    else:
        both = first.keys() & rows.keys()
        line += f" | against the first, on {len(both)} tasks: gained {sum(rows[k]['success'] and not first[k]['success'] for k in both)} lost {sum(first[k]['success'] and not rows[k]['success'] for k in both)}"
    print(line)
