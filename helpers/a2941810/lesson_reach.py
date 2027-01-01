"""How far from the robot is the told piece where a lesson begins, and where is a place's goal (mm)? For the draw of loop_fresh.py (262ce8a1, Jan 1 11:36Z: far pieces first). CPU, 3 processes, only new lessons. usage: lesson_reach.py"""
import json
from multiprocessing import Pool
import os
from pathlib import Path

import numpy as np

W, P = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'loop'
FILE = W / 'lesson-reach.json'


def look(a):
    from so101.trajectory_data import load_trajectory
    try:
        t = load_trajectory(P / 'answered/trajectories' / a['trajectory'])
        start = (a.get('frames') or {}).get('start', 0)
        own = np.asarray(t['body_poses_xyz_wxyz'][start], float).reshape(-1, 7)[a['target'], :2]
        goal = t.command.get('goal_xy')
        return a['trajectory'], [round(1e3 * float(np.hypot(*own))), None if goal is None else round(1e3 * float(np.hypot(*goal[:2])))]
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        return a['trajectory'], None


if __name__ == '__main__':
    known = json.loads(FILE.read_text()) if FILE.exists() else {}
    new = [a for f in ('answered', 'answered-held') for a in map(json.loads, (P / f'{f}.jsonl').read_text().splitlines()) if a['trajectory'] not in known and a.get('target') is not None]
    with Pool(3) as pool:
        known.update(pool.map(look, new, chunksize=16))
    part = FILE.with_suffix('.part')
    part.write_text(json.dumps(known))
    part.replace(FILE)
    v = [x for x in known.values() if x]
    print('REACH', len(new), 'new; pieces beyond 28 cm', sum(x[0] > 280 for x in v), 'beyond 30', sum(x[0] > 300 for x in v), 'goals beyond 27 cm', sum((x[1] or 0) > 270 for x in v), 'of', len(known))
