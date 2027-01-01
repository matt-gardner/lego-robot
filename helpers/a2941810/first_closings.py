"""The first closing at the piece of every try that failed without lifting it. usage: first_closings.py FOLDER ... -> results/first-closings.jsonl {folder, attempt, start, target, time_s, decision (number of the plan carried out), joints_rad, piece_xyz_wxyz}"""
import json, os, sys
from pathlib import Path
import numpy as np
import push_panel as p
P, out = Path(os.environ['LEGO_PLANNER']), []
for folder in sys.argv[1:]:
    for r in map(json.loads, open(P / 'other-commands' / folder / 'attempts/attempts.jsonl')):
        if r['success']:
            continue
        m, d = (np.load(P / 'other-commands' / folder / 'attempts' / k / f"{r['attempt']}.npz") for k in ('motion', 'decisions'))
        q, body = np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float)[:, r['target']]
        up = np.flatnonzero(body[:, 2] > body[0, 2] + .015); end = up[0] if len(up) else len(q)
        h = np.array([p.hand(j) for j in q[:end]]) - body[:end, :3]
        near = (np.linalg.norm(h[:, :2], axis=1) < .03) & (h[:, 2] < .035)
        shuts = [f for f in range(1, end) if near[f] and q[f, 5] <= -.05 < q[f - 1, 5]]
        if not shuts:
            continue
        f = shuts[0]
        while f > 0 and q[f - 1, 5] > q[f, 5] + .002:  # Back to where the jaws begin to shut.
            f -= 1
        time = float(m['time_s'][f]) if 'time_s' in m.files else float(d['time_s'][0]) + f / 30
        k = int(np.searchsorted(d['time_s'], time + 1e-6) - 1)
        out.append(dict(folder=folder, attempt=r['attempt'], start=r['start'], target=r['target'], time_s=round(time, 3), decision=max(k, 0), joints_rad=q[f].tolist(), piece_xyz_wxyz=body[f].tolist(), piece_at_start=body[0].tolist()))
f = P / 'results/first-closings.jsonl'
f.write_text(''.join(json.dumps(r) + '\n' for r in out))
print(len(out), {x: sum(r['folder'] == x for r in out) for x in sys.argv[1:]}, 'piece moved before it, mm', np.percentile([1e3 * np.linalg.norm(np.subtract(r['piece_xyz_wxyz'][:2], r['piece_at_start'][:2])) for r in out], [25, 50, 75]).round(1))
