"""Second recordings from the same state with another goal (05e6eddd, two-goals-*): do they pass the build's checks, and is the moment really the same but for the goal? usage: test_two_goals.py FOLDER (below other-commands)      CPU"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.corrections import beginning, decision_frame, refusal, windows_of
from so101.sft_view import SftView, current, upcoming_piles
from so101.trajectory_data import load_trajectory
from push_panel import hand

P, D = Path(os.environ['LEGO_PLANNER']) / 'other-commands', Path(os.environ['LEGO_ROOT']) / 'data'
main = SftView(D / 'sft/revisions' / current(D / 'sft'))
waiting, barred = upcoming_piles(D / 'sft').values(), set(json.loads((Path(__file__).parent / 'barred-piles.json').read_text())['barred'])
folder, good, bad = P / sys.argv[1], 0, 0
where = {}
for f in P.glob('*/trajectories/pile_*/traj_*'):
    where.setdefault(f'{f.parent.name}/{f.name}', f)
where.update({f'{f.parent.name}/{f.name}': f for f in folder.glob('trajectories/pile_*/traj_*')})  # Its own copy first: working folders hold the same names.
rows = [json.loads(line) for line in (folder / 'pairs.jsonl').read_text().splitlines() if '"second"' in line] if (folder / 'pairs.jsonl').exists() else json.loads((folder / 'pairs.json').read_text())
rows = [r for r in (rows if isinstance(rows, list) else list(rows.values())) if 'second' in r]
name = lambda r, k: '/'.join(r[k].split('/')[-2:])
for r in rows:
    t = [load_trajectory(where[name(r, k)]) for k in ('original', 'second')]
    why = [refusal(x.validate(), main, waiting, False) for x in t]
    f = [decision_frame(x) for x in t]
    same = beginning(t[0]) == beginning(t[1]) and f[0] == f[1]
    ids = [(x.doc['correction'].get('same_state') or {}).get('id') for x in t]
    own, out = t[0].command['target_index'], []
    for x, frame in zip(t, f):
        piece, joints = np.asarray(x['body_poses_xyz_wxyz'])[:, own, :3], np.asarray(x['joint_positions_rad'])
        far = [100 * np.linalg.norm(hand(joints[i]) - piece[i]) for i in (max(frame - 3, 0), frame, min(frame + 50, len(joints) - 1))]
        out.append((round(1000 * float(np.linalg.norm(piece[frame, :2] - np.asarray(x.command['goal_xy'], float))), 1), [round(float(v), 1) for v in far], len(joints) - frame, sum(len(w[2]) for w in windows_of(x)), [w[0][0] for w in windows_of(x)][:1]))
    fine = not any(why) and same and ids[0] == ids[1] is not None and r['goals_apart_mm'] >= 8 and out[0][1][2] < out[0][1][1] - 2 and out[1][1][2] > out[1][1][1] - .5 and t[0].doc['pile_id'] not in barred  # By what the hand does: the piece's origin is not the point the goal is for.
    if 'at-piece' in sys.argv[1]:  # Hand still at the piece: the first answer stays; the second leaves, or pushes another way.
        moved = [o[1][2] - o[1][1] for o in out]
        fine = not any(why) and same and ids[0] == ids[1] is not None and r['goals_apart_mm'] >= 8 and max(o[1][1] for o in out) < 8 and moved[0] <= 2 and (moved[1] > 3 or moved[1] <= 2) and t[0].doc['pile_id'] not in barred
    good, bad = good + fine, bad + (not fine)
    if len(rows) < 12 or not fine:
        print('OK ' if fine else 'NO ', name(r, 'original'), '| refused', why, '| same to the decision', same, '| state ids equal', ids[0] == ids[1], '| (goal off mm, hand cm before/at/1.7 s after, pictures after, windows):', *out)
print(good, 'good,', bad, 'not')
