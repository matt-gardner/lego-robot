"""What a window of every correction shows, by its own first frame, for the draw's ``swap``. usage: kinds_table.py SET BLIND-FOLDER OUT.json [--all]
Grasp: 'unseen' before the piece is in view; then, until 0.3 s before the jaws close, 'stay', 'between' or 'turn' by the roll still to go (under 5, to 15, more degrees); then 'closing'.
Place: 'carry' until 1.5 s before the jaws open, 'lower' until 0.3 s before, then 'open'; 'keep' if they never open. Other commands: 'any'."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np

W, DATA = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data'
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
ROLL, JAW = 4, 5
NEAR = os.environ.get('NEAR_KINDS') == '1'  # From R3 on: 'near, up to 5', 'near, 5 to 15', 'near, over 15' while the hand is within 15 mm beside and above where it closes. A table made without it must not be continued with it.


def rows_of(names):
    """``[[first frame, kind], ...]``: only where the kind changes."""
    return [[i, name] for i, name in enumerate(names) if i == 0 or names[i - 1] != name]


def kinds(job):
    from so101.off_path import robot_of
    from so101.trajectory_data import load_trajectory
    rid, command, folder, about = job
    if command not in ('grasp', 'place'):
        return rid, [[0, 'any']]
    trajectory = load_trajectory(folder)
    joints = np.degrees(np.asarray(trajectory['joint_positions_rad']))
    if command == 'grasp':
        closes, seen = about['closes'], about['seen']
        if closes is None:
            return rid, [[0, 'never closes']]
        last, names = joints[min(closes, len(joints) - 1), ROLL], []
        near = np.zeros(len(joints), bool)
        if NEAR:  # The hand is where it closes; what it still has to turn there counts as its own kind (coordinator, R3).
            robot, radians = robot_of(trajectory), np.asarray(trajectory['joint_positions_rad'])
            hand = np.array([robot.hand(q) for q in radians])
            gap = hand - hand[min(closes, len(hand) - 1)]
            near = (np.linalg.norm(gap[:, :2], axis=1) <= .015) & (gap[:, 2] <= .015)
        for frame in range(len(joints)):
            left = abs(last - joints[frame, ROLL])
            names.append('closing' if frame > closes - 9 else f"near, {'up to 5' if left <= 5 else '5 to 15' if left <= 15 else 'over 15'}" if near[frame] else 'unseen' if seen is None or frame < seen else 'stay' if left < 5 else 'turn' if left > 15 else 'between')
        return rid, rows_of(names)
    jaw = joints[:, JAW]
    shut = np.flatnonzero(jaw < jaw.min() + .2 * (jaw[-1] - jaw.min())) if jaw[-1] - jaw.min() > 5 else []
    if not len(shut):
        return rid, [[0, 'keep']]
    opens = int(shut[-1]) + 1
    return rid, rows_of(['open' if frame > opens - 9 else 'lower' if frame > opens - 45 else 'carry' for frame in range(len(joints))])


if __name__ == '__main__':
    store = DATA / 'corrections' / sys.argv[1] / 'sft'
    report = json.loads((store / 'revisions' / json.loads((store / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
    about, out = json.loads((W / sys.argv[2] / 'corrections.json').read_text()), Path(sys.argv[3])
    known = json.loads((W / os.environ['KNOWN']).read_text()) if os.environ.get('KNOWN') else {}
    rows = report['recordings']
    jobs = [(rid, row['command'], str(store.parent / 'trajectories' / row['trajectory']), about.get(rid)) for rid, row in rows.items() if rid not in known]
    found = {rid: known[rid] for rid in rows if rid in known}
    with ProcessPoolExecutor(int(os.environ.get('PROCESSES', 4))) as pool:
        found.update(pool.map(kinds, jobs, chunksize=32))
    out.write_text(json.dumps(found))
    from collections import Counter
    print(len(found), 'recordings,', len(jobs), 'read now |', dict(Counter((rows[rid]['command'], name) for rid, own in found.items() for _, name in own)))
