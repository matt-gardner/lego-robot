"""Which lessons start with SHUT jaws just after an empty closing, and what was wrong there (262ce8a1, Jan 1 08:20Z: 2 windows a step too high, 2 at the right height but beside or turned). Judged by the lesson itself: from the hand where it is taught from to the hand where the planner closes. Writes retry-kinds.json {trajectory: [kind, mm from the robot]}; what it knows it does not read again. CPU, short. usage: retry_kinds.py"""
from collections import Counter
import json
from multiprocessing import Pool
import os
from pathlib import Path

import numpy as np

W, P = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'loop'
FILE = W / 'retry-kinds.json'
SHUT = np.radians(15.)


def look(a):
    from scipy.spatial.transform import Rotation
    from push_panel import hand
    from so101.trajectory_data import load_trajectory
    from wrist_side import beside, pose
    try:
        t = load_trajectory(P / 'answered/trajectories' / a['trajectory'])
        i, k = a['frames']['start'], a['frames']['closes']
        q = np.asarray(t['joint_positions_rad'], float)
        own = np.asarray(t['body_poses_xyz_wxyz'][i], float).reshape(-1, 7)[a['target'], :3]
        k = min(k, len(q) - 1)
        here, there = hand(q[i]), hand(q[k])
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        return a['trajectory'], None
    lower, side = 1e3 * (here[2] - there[2]), 1e3 * float(np.linalg.norm((here - there)[:2]))
    turned = float(beside(pose(q[i]), pose(q[k])))
    if q[i, 5] > SHUT or np.linalg.norm(here[:2] - own[:2]) > .06 or here[2] - own[2] > .08:
        kind = None
    else:
        kind = 'high' if lower > 10 else 'right height' if abs(lower) <= 10 and (side > 8 or turned > 15) else None
    return a['trajectory'], [kind, round(1e3 * float(np.hypot(*own[:2])))]


def main():
    known = json.loads(FILE.read_text()) if FILE.exists() else {}
    lines = [a for f in ('answered', 'answered-held') for a in map(json.loads, (P / f'{f}.jsonl').read_text().splitlines())]
    new = [a for a in lines if a['trajectory'] not in known and a.get('frames') and a['command'] in ('grasp', 'place') and a.get('target') is not None and (a.get('kind') or '').split(': ')[-1] in ('after an empty closing', 'closed too high', 'closed far beside', 'closes empty', 'stands too high')]
    with Pool(3) as pool:
        known.update(pool.map(look, new, chunksize=16))
    part = FILE.with_suffix('.part')
    part.write_text(json.dumps(known))
    part.replace(FILE)
    kinds = Counter((v[0], 'beyond 28 cm' if v[1] > 280 else 'nearer') for v in known.values() if v)
    print('RETRY LESSONS', len(new), 'new,', {f'{a}, {b}': n for (a, b), n in sorted(kinds.items(), key=str)})


if __name__ == '__main__':
    main()
