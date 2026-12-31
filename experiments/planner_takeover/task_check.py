"""Tasks whose told piece has no grasp at the start. usage: task_check.py OUT.jsonl PROCESSES FILE ...      a row a (trajectory, piece); goes on where it stopped
fits     the usual search (recorded_grasps, every option, fit), from the start of the recording
near     the search from the hand as answers use it (turned_near_piece.fitting), at the same place
options  sides that two parallel jaws could meet at all; 0: too wide, or no parallel sides where the jaws can come"""
import json, multiprocessing, sys
from pathlib import Path
import loop_worker as W
import numpy as np
from so101 import arm_planner as planner, grasp_continuation as grasping
from so101.trajectory_data import load_trajectory


def one(row):
    try:
        rec = load_trajectory(W.DATA / row['recordings'] / 'trajectories' / row['trajectory'], piles=W.DATA / 'data/piles', robots=W.DATA / 'data/robot')
        arm, t = W.place_error.ARM, row['target']
        arm.slanted = True
        q = rec['joint_positions_rad'][0].astype(float)
        scene = planner.Scene(rec.pile.part_bytes, rec['body_poses_xyz_wxyz'][0].astype(float), rec.static_boxes)
        obstacles = grasping.Obstacles(scene, t)
        seed, options = grasping.recorded_grasps(arm, scene, t, np.r_[scene.centre(t), arm.site(arm.home)[3:]])
        fits = next((k for k, option in enumerate(options) if grasping.fit(arm, obstacles, option, seed) is not None), None)
        near = 0 if fits is not None else len(W.loop_answers.fitting(arm, scene, t, arm.site(q), q))
        return dict(row, options=len(options), fits=fits, near=near, above=int(planner.covered(scene, t)), size=[round(float(v) * 1e3) for v in np.ptp(scene.clouds[t], axis=0)])
    except Exception as error:
        return dict(row, error=f'{type(error).__name__}: {error}'[:200])


if __name__ == '__main__':
    out = Path(sys.argv[1])
    done = {(r['trajectory'], r['target']) for r in W.lines(out)}
    jobs = {}
    for path in sys.argv[3:]:
        rows = W.lines(Path(path)) if path.endswith('jsonl') else json.loads(Path(path).read_text())
        for r in rows:
            if r['command'] in ('grasp', 'place') and (r['trajectory'], r['target']) not in done:
                jobs[r['trajectory'], r['target']] = {k: r.get(k) for k in ('trajectory', 'target', 'command', 'source', 'recordings', 'pieces')} | dict(file=Path(path).name)
    print(len(jobs), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(int(sys.argv[2]), W.begin, maxtasksperchild=20) as pool, out.open('a') as file:
        for row in pool.imap_unordered(one, jobs.values()):
            file.write(json.dumps(row) + '\n')
            file.flush()
