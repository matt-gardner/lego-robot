"""usage: strokes.py LINKS.json OUT.pkl PROCESSES [ID,ID,...]. For every push: each stroke, how far it brought the piece toward the goal, whether the hand slid past it. Only reads."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import pickle
import sys

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

B = Path('/mnt/data/lego-planner-takeover')
DATA = B / 'data'
state = {}


def row_of(item):
    rid, folder = item
    try:
        if 'arm' not in state:
            state['arm'] = planner.Arm(str(DATA / 'robot' / ROBOT))
        rec = load_trajectory(Path(folder), piles=DATA / 'piles', robots=DATA / 'robot')
        doc, command = rec.doc, rec.command
        if command['phrase'] != 'push':
            return None
        entry = doc.get('correction') or dict(decision_tick=doc['prefix_ticks'] or 0, kind='recording')
        d, target, goal = int(entry['decision_tick']), command['target_index'], np.array(command['goal_xy'])
        phase, q, bodies = rec['tick_phase'][d:], rec['tick_joint_positions_rad'], rec['body_poses_xyz_wxyz'].astype(float)
        raw = rec.parts[target]
        cloud = planner.surface_points(json.dumps(raw) if isinstance(raw, dict) else raw)

        def centre(tick):
            p = bodies[min(int(np.searchsorted(rec.observation_ticks, d + tick)), len(bodies) - 1), target]
            return planner.box_centre(cloud @ planner.rotation(p[3:]).T + p[:3])[:2]

        def hand(tick):
            return state['arm'].site(q[min(d + tick, len(q) - 1)])[:2]
        on = np.flatnonzero(phase == 'push')
        strokes = []
        if len(on):
            for part in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1):
                a, b = int(part[0]), int(part[-1])
                p0, p1, h0, h1 = centre(a), centre(b), hand(a), hand(b)
                way = goal - p0
                far = np.linalg.norm(way)
                way = way / max(far, 1e-6)
                strokes.append(dict(start_s=a / 500, end_s=b / 500, before_mm=far * 1e3, after_mm=float(np.linalg.norm(goal - p1) * 1e3), piece_mm=float(np.linalg.norm(p1 - p0) * 1e3),
                                    hand_mm=float((h1 - h0) @ way * 1e3), hand_behind_mm=float((p0 - h0) @ way * 1e3), hand_past_mm=float((h1 - p1) @ way * 1e3)))
        order = [str(phase[i]) for i in np.r_[0, np.flatnonzero(phase[1:] != phase[:-1]) + 1]] if len(phase) else []
        return dict(id=rid, folder=folder, pile=doc['pile_id'], kind=entry['kind'], stage=entry.get('stage'), moment=entry.get('moment'), differs=entry.get('differs'), order=order, seconds=len(phase) / 500, strokes=strokes, end_mm=float(np.linalg.norm(goal - centre(len(phase))) * 1e3), outcome=doc['outcome'], correction={k: v for k, v in entry.items() if k not in ('twin',)})
    except Exception as error:
        return dict(id=rid, folder=folder, error=f'{type(error).__name__}: {error}')


def main():
    links = json.loads(Path(sys.argv[1]).read_text())['link']
    items = [(i, s.replace('/Volumes/App Storage/lego-robot/planner', str(B))) for i, s in links.items()]
    if len(sys.argv) > 4:
        items = [x for x in items if x[0].endswith(tuple(sys.argv[4].split(',')))]
        for x in items:
            print(json.dumps(row_of(x), indent=1, default=str)[:5000])
        return
    with ProcessPoolExecutor(int(sys.argv[3]), mp_context=multiprocessing.get_context('spawn'), max_tasks_per_child=60) as pool:
        rows = []
        for n, r in enumerate(pool.map(row_of, items, chunksize=10)):
            if r:
                rows.append(r)
            if n % 1000 == 0:
                print(n, flush=True)
    Path(sys.argv[2]).write_bytes(pickle.dumps(rows))
    print('STROKES-DONE', len(rows), sum('error' in r for r in rows))


if __name__ == '__main__':
    main()
