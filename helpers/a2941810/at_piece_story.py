"""What the failed tries really did at the piece: how long open, how often the jaws shut there, and whether they gripped anything. usage: at_piece_story.py FOLDER ..."""
import json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
import push_panel as p
P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
for folder in sys.argv[1:]:
    out = {True: [], False: []}
    for r in map(json.loads, open(P / folder / 'attempts/attempts.jsonl')):
        m = np.load(P / folder / 'attempts/motion' / f"{r['attempt']}.npz")
        q, b = np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float)[:, r['target'], :3]
        up = np.flatnonzero(b[:, 2] > b[0, 2] + .015); end = up[0] if len(up) else len(q)
        h = np.array([p.hand(j) for j in q[:end]]) - b[:end]
        near = (np.linalg.norm(h[:, :2], axis=1) < .03) & (h[:, 2] < .035)
        open_ = q[:end, 5] > -.05
        shuts = [f for f in range(1, end) if near[f] and not open_[f] and open_[f - 1]]
        first = int(np.argmax(near)) if near.any() else None
        out[bool(r['success'])].append(dict(arrives=near.any(), open_s=(near & open_).sum() / 30, shut_s=(near & ~open_).sum() / 30, shuts=len(shuts), first_shut=(near[:shuts[0]] & open_[:shuts[0]]).sum() / 30 if shuts else None,
                                            jaw=float(np.degrees(q[min(shuts[0] + 20, len(q) - 1), 5])) if shuts else None, lifted=bool(len(up)), length=len(q) / 30))
    for ok in (True, False):
        o = out[ok]
        some = lambda k: np.percentile([x[k] for x in o if x[k] is not None] or [0], [25, 50, 75]).round(1).tolist()
        print(folder, 'succeeded' if ok else 'failed', len(o), '| arrives', sum(x['arrives'] for x in o), '| open at the piece s', some('open_s'), '| shut there s', some('shut_s'), '| shuts there', dict(sorted(Counter(x['shuts'] for x in o).items())), '| open before the first shutting s', some('first_shut'), '| lifted', sum(x['lifted'] for x in o), '| length s', some('length'))
