"""Of the stands at the piece whose answer does not close or go down at once: does the hand first MOVE (a correction) or wait? CPU. usage: stand_moves.py round-rlN after stand_keys.py: puts into stand-keys.json 'move' {recording: [keys]} for grasps and leaves only the waiting ones in 'later'"""
from collections import Counter
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def look(job):
    from so101.trajectory_data import load_trajectory
    from push_panel import hand
    folder, keys = job
    t = load_trajectory(folder)
    told, ticks, out = np.asarray(t['requested_joint_targets_rad']), np.asarray(t.observation_ticks), []
    for key in keys:
        tick = ticks[int(key.rsplit(':', 1)[1])]
        rows = told[np.minimum(np.round(tick + np.arange(50) / 30 / .002).astype(int), len(told) - 1)]
        far = lambda n: (1e3 * max(np.linalg.norm(hand(r) - hand(rows[0])) for r in rows[1:n:3]), float(np.degrees(np.abs(rows[:n, :5] - rows[0, :5])).max()))
        shut = rows[:, 5] < rows[0, 5] - .1
        out.append((key, t.command['phrase'], *far(16), *far(50), int(np.argmax(shut)) if shut.any() else 99))
    return out


if __name__ == '__main__':
    from so101.control_model.rolling_resident import Snapshot
    C = Path(os.environ['LEGO_ROOT']) / 'data/corrections' / sys.argv[1]
    s, stand = Snapshot(C / 'sft'), json.loads((W / 'stand-keys.json').read_text())
    assert stand['set'] == sys.argv[1] and 'move' not in stand
    R, of = s.view.report['recordings'], {}
    for key in stand['later']:
        of.setdefault(R[s.segments[s.data[key][2]][0]['recording_id']]['trajectory'], []).append(key)
    with Pool(6) as pool:
        rows = [r for own in pool.imap_unordered(look, [(C / 'trajectories' / name, keys) for name, keys in of.items()], chunksize=16) for r in own]
    move = [r for r in rows if r[2] >= 3 or r[3] >= 4]
    print('stands', len(rows), {c: (sum(r[1] == c for r in move), 'move within 0.5 s', sum(r[1] == c for r in rows)) for c in ('grasp', 'place')}, 'recordings that move', len({r[0].rsplit(':', 1)[0] for r in move}))
    rest = [r for r in rows if not (r[2] >= 3 or r[3] >= 4)]
    print('others: close within 1.6 s', sum(r[6] < 50 for r in rest), 'move later', sum(r[6] >= 50 and (r[4] >= 3 or r[5] >= 4) for r in rest), 'of', len(rest))
    near = {}
    for r in move:
        if r[1] == 'grasp' and r[4] <= 30:  # Goes on beside the piece: a correction, not a way off.
            near.setdefault(s.segments[s.data[r[0]][2]][0]['recording_id'], []).append(r[0])
    stand.update(later=sorted(r[0] for r in rest), move=near)  # Only waiting ones give up places from now on (21f1f7ff, Dec 31: closing on the spot failed at 11 of 11 stands, so a small shift first is the right answer there).
    part = W / 'stand-keys.part'
    part.write_text(json.dumps(stand))
    part.replace(W / 'stand-keys.json')
    print('MOVES FIRST', len(near), 'grasps', sum(map(len, near.values())), 'windows; waiting', len(rest))
