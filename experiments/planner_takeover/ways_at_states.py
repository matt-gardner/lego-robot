"""Every way in which a grasp fits, at single states of recordings. Geometry only. usage: ways_at_states.py DATA JOBS.json OUT_FOLDER [PROCESSES]

JOBS has rows ``{view, key, folder, frame, evaluation}``; "DATA/" in ``folder`` stands for DATA. Writes ways-eval.json, then
ways-train.json. ``way``, ``ways`` and ``end`` say how the jaws close seen from above, in radians modulo half a turn; ``left``
and ``end_ok`` are degrees to the nearest fitting way, of the hand now and of the hand when this recording closes its jaws.
"""
import json
import math
import multiprocessing
from pathlib import Path
import sys

from planner_takeover import PATIENT_S  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turned_near_piece import between, closing_way, fitting


def study(job):
    data, row = job
    known = dict(view=row['view'], key=row['key'])
    try:
        demo_recorder.engine(wheels=data / 'engine')
        arm = planner.Arm(str(data / 'robot' / ROBOT))
        recording = load_trajectory(Path(row['folder'].replace('DATA', str(data), 1) if row['folder'].startswith('DATA/') else row['folder']), piles=data / 'piles', robots=data / 'robot')
        target, frame = recording.command['target_index'], row['frame']
        joints, tick = recording['joint_positions_rad'][frame].astype(float), int(recording.observation_ticks[frame])
        scene = planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][frame].astype(float), recording.static_boxes)
        hand = arm.site(joints)
        found = fitting(arm, scene, target, hand, joints)
        way, ways = closing_way(planner.rotation(hand[3:])), [w for _, _, w in found]
        flat = scene.clouds[target][:, :2] - scene.clouds[target][:, :2].mean(0)
        sides = sorted((float(np.ptp(flat @ axis)) * 1e3 for axis in np.linalg.svd(flat, full_matrices=False)[2]), reverse=True)
        out = dict(known, pile=recording.doc['pile_id'], way=way, ways=sorted({round(w, 3) for w in ways}), left=math.degrees(min(between(way, w) for w in ways)) if ways else None,
                   mm=float(min(np.linalg.norm(site - hand[:3]) for site, _, _ in found) * 1e3) if found else None, piece=sides,
                   centre_mm=float(np.linalg.norm(scene.clouds[target].mean(0) - hand[:3]) * 1e3), height_mm=float(hand[2] - planner.TABLE_Z) * 1e3)
        close = np.flatnonzero(recording['tick_phase'][tick:] == 'close')
        if len(close):
            end = closing_way(planner.rotation(arm.site(recording['tick_joint_positions_rad'][tick + close[0]].astype(float))[3:]))
            out.update(end=end, end_ok=math.degrees(min(between(end, w) for w in ways)) if ways else None, close_s=float(close[0] * DT))
        return out
    except Exception as error:
        return dict(known, error=f'{type(error).__name__}: {error}'[:200])


def main():
    data, jobs, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    for name, wanted in (('eval', True), ('train', False)):
        work = [(data, row) for row in jobs if row['evaluation'] == wanted]
        with multiprocessing.get_context('spawn').Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 14, maxtasksperchild=40) as pool:
            rows = pool.map(study, work, chunksize=2)
        stage = out / f'.ways-{name}.json.new'
        stage.write_text(json.dumps(rows))
        stage.rename(out / f'ways-{name}.json')
        bad = [row['error'] for row in rows if 'error' in row]
        print(name, len(rows), 'states;', len(bad), 'errors', sorted(set(bad))[:3], '; without a fitting grasp', sum('error' not in row and row['left'] is None for row in rows), flush=True)


if __name__ == '__main__':
    main()
