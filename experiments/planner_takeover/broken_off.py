"""Which published grasps begin with the jaws closing on the piece, and open them again or begin anew? usage: broken_off.py DATA OUT.json SET ...

Only the state at the decision is looked at, with so101.grasp_continuation's own rules; nothing is simulated. A piece that is
touched counts as in place if the hand rests at a grasp around it, as the planner now has it.
"""
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import compare_motion
from so101 import arm_planner as planner
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory


def look(job):
    data, folder = job
    if compare_motion.ROBOT is None:
        compare_motion.begin(str(data / 'robot' / compare_motion.ROBOT_FILE))
    arm, doc = compare_motion.ROBOT, json.loads((folder / 'trajectory.json').read_text())
    correction, tick, target = doc['correction'], doc['correction']['decision_tick'], doc['command']['target_index']
    source = load_trajectory(data / 'trajectories' / correction['recording'])
    with np.load(folder / 'motion.npz') as file:
        q, orders, phase, times, bodies = (file[key] for key in ('tick_joint_positions_rad', 'requested_joint_targets_rad', 'tick_phase', 'time_s', 'body_poses_xyz_wxyz'))
    poses = np.asarray(bodies[int(np.argmin(np.abs(times - tick * DT)))], float)
    scene = planner.Scene(source.pile.part_bytes, poses, source.static_boxes)
    recorder = SimpleNamespace(q=q[:tick + 1], request=orders[tick - 1], requested=orders[:tick])
    demo = SimpleNamespace(target=target, scene=scene, pose=poses[target], points=lambda: scene.clouds[target],
                           world=SimpleNamespace(joints=lambda: q[tick], poses=lambda: poses, current_arm_contacts=lambda: ()), arm=arm, recorder=recorder)
    going = continuation.Continuation.__new__(continuation.Continuation)
    going.demo, going.recorder, going.arm = demo, recorder, arm
    frame = round(1 / 30 / DT)
    going.speed = (orders[tick - 1] - orders[tick - 1 - frame]) / (frame * DT)
    going.stuck, going.touches = continuation.is_stuck(recorder, arm), []
    going.stands = bool(np.linalg.norm(arm.site(q[tick])[:3] - arm.site(q[tick - 25])[:3]) / .05 < continuation.IN_PLACE[3])
    first_in_place = going.in_place()
    going.touches = [target]
    after = orders[tick:, 5]
    opens = float(after[:round(1. / DT)].max() - orders[tick - 1, 5])
    lifted = float(poses[target][2] - bodies[0][target][2])
    return dict(id=doc['trajectory_id'], set=folder.parents[2].name, kind=correction['kind'], closes=bool(going.closes()), in_place=bool(first_in_place), in_place_touching=bool(going.in_place()), opens_deg=float(np.degrees(opens)),
                jaw_order_deg=float(np.degrees(orders[tick - 1, 5])), jaw_speed_deg=float(np.degrees(going.speed[5])), lifted_mm=lifted * 1e3, begins_with=str(phase[tick]))


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    jobs = [(data, path.parent) for folder in map(Path, sys.argv[3:]) for path in sorted(folder.glob('trajectories/*/traj_*/trajectory.json'))]
    with multiprocessing.get_context('spawn').Pool(5) as pool:
        rows = pool.map(look, jobs, chunksize=20)
    out.write_text(json.dumps(rows))
    concerned = [row['id'] for row in rows if row['kind'] != 'carry on' and (row['closes'] or row['in_place_touching']) or row['kind'] == 'carry on' and (row['jaw_speed_deg'] < -3 or row['lifted_mm'] > 5)]
    out.with_suffix('.ids.json').write_text(json.dumps(concerned))
    print(len(rows), 'recordings,', len(concerned), 'to make again')
    for name in sorted({row['set'] for row in rows}) + [None]:
        some = [row for row in rows if name in (None, row['set'])]
        ready = [row for row in some if (row['closes'] or row['in_place_touching'])]
        print(name or 'ALL', len(some), '| in place or closing', len(ready), Counter(row['kind'] for row in ready), '| of these open again by over 1 deg', sum(row['opens_deg'] > 1 for row in ready if row['kind'] != 'carry on'),
              '| carry on, jaws already closing', sum(row['kind'] == 'carry on' and row['jaw_speed_deg'] < -3 for row in some), '| already lifted over 5 mm', sum(row['lifted_mm'] > 5 and row['kind'] == 'carry on' for row in some))


if __name__ == '__main__':
    main()
