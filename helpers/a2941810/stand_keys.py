"""The windows in which the hand stands at the piece with open jaws, and what the right answer does (Matt's tries hover there, Dec 31): for draws.py (ACT_NOW, ACT_NOW_PLACE).
now: shuts, or goes down 6 mm, within the 0.5 s carried out. later: neither. usage: stand_keys.py round-rlN   -> stand-keys.json {set, now: {grasp: {recording: [keys]}, place: {...}}, later: [keys]}      CPU, some minutes"""
from collections import Counter
import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys

import numpy as np

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def read(name):
    found = json.loads((W / 'stand-keys.json').read_text())
    if found['set'] != name:
        raise ValueError(f"stand-keys.json is for {found['set']}, not {name}: run stand_keys.py {name}")
    return found


def look(job):
    global measure
    from so101.trajectory_data import load_trajectory
    import quick
    from push_panel import hand
    folder, rid, command, keys = job
    if 'measure' not in globals():
        measure = quick.Quick()
    t = load_trajectory(folder)
    q, bodies = np.asarray(t['joint_positions_rad'], float), np.asarray(t['body_poses_xyz_wxyz'])[:, t.command['target_index'], :3]
    told, ticks, found = np.asarray(t['requested_joint_targets_rad']), np.asarray(t.observation_ticks), []
    for key in keys:
        f = int(key.rsplit(':', 1)[1])
        if q[f, 5] <= -.05 or bodies[f, 2] > bodies[0, 2] + .01 or np.abs(np.degrees(q[f] - q[max(f - 3, 0)])).max() >= 1:
            continue
        now = hand(q[f])
        if np.linalg.norm((now - bodies[f])[:2]) >= .03 or now[2] - bodies[f, 2] >= .035 or np.linalg.norm(now - hand(q[max(f - 3, 0)])) >= .001:
            continue
        rows = told[np.minimum(np.round(ticks[f] + np.arange(50) / 30 / .002).astype(int), len(told) - 1)]
        first, _, drop, _ = (x[0] for x in measure(rows[None], told[None, max(int(ticks[f]) - 1, 0)]))
        found.append((key, bool(0 <= first < 15 or drop >= 6)))
    return rid, command, found


def main():
    from so101.control_model.rolling_resident import Snapshot
    C = Path(os.environ['LEGO_ROOT']) / 'data/corrections' / sys.argv[1]
    s, keys = Snapshot(C / 'sft'), {}
    R = s.view.report['recordings']
    for key, (_, _, segment, _, _) in s.data.items():
        rid = s.segments[segment][0]['recording_id']
        if R[rid]['command'] in ('grasp', 'place'):
            keys.setdefault(rid, []).append(key)
    now, later = dict(grasp={}, place={}), []
    with Pool(8) as pool:
        for rid, command, found in pool.imap_unordered(look, [(C / 'trajectories' / R[rid]['trajectory'], rid, R[rid]['command'], own) for rid, own in sorted(keys.items())], chunksize=16):
            if own := [key for key, act in found if act]:
                now[command][rid] = own
            later += [key for key, act in found if not act]
    part = W / 'stand-keys.part'
    part.write_text(json.dumps(dict(set=sys.argv[1], now=now, later=sorted(later))))
    part.replace(W / 'stand-keys.json')
    print('STANDS', sys.argv[1], {c: (len(own), 'recordings', sum(map(len, own.values())), 'windows act now') for c, own in now.items()}, 'later', len(later), 'windows')


if __name__ == '__main__':
    main()
