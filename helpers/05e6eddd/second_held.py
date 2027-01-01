"""second_held.py OUT.jsonl [LIST.jsonl ROOT]   My lessons in which another piece comes along while the told one is in the air, and whether a finger touches it there. Places, pushes and grasps.

The moments are those at which the told piece is off its resting place and the other one goes with it; at twelve of them the engine is set up again and asked for contacts, and the gap between fingers and that piece is measured, as 21f1f7ff's second_piece.study does for grasps. Read only. May be run again: it goes on where it was."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import elsewhere
import second_piece
from collect_trajectories import ROBOT
from so101 import arm_planner as planner, demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, build_world
from so101.pile_state import load_pile

B = Path('/mnt/data/lego-planner-takeover')
L, D = B / 'loop', B / 'data'


def together(motion, tick, target):
    """``(frames, pieces)``: pieces that go with the told one while it is in the air, and the frames at which one of them does.

    In the air: over 5 mm above the lowest height it has in the answer. Going with it: over ten frames its way differs by under 4 mm from the told one's, which is over 10 mm long. A neighbour that is only shoved aside or falls does not."""
    start = int(np.searchsorted(motion['time_s'], tick * DT - 1e-6))
    places = motion['body_poses_xyz_wxyz'][start:, :, :3].astype(float)
    if len(places) < 12:
        return [], []
    air = places[:, target, 2] - places[:, target, 2].min() > .005
    found = np.zeros(places.shape[:2], bool)
    steps = places[10:] - places[:-10]
    own = steps[:, target]
    with_it = (np.linalg.norm(steps - own[:, None], axis=2) < .004) & (np.linalg.norm(own, axis=1) > .010)[:, None] & air[:-10, None] & air[10:, None]
    found[5:-5] = with_it
    found |= (places[:, :, 2] - places[0, :, 2] > second_piece.ALONG) & air[:, None]  # One that is hinged up by the told piece swings and does not keep step with it.
    found[:, target] = False
    pieces = [int(k) for k in np.flatnonzero(found.sum(0) >= 3)]  # A tenth of a second of it at the least.
    return [int(k) + start for k in np.flatnonzero(found[:, pieces].any(1))] if pieces else [], pieces


def study(arm, folder):
    doc = json.loads((folder / 'trajectory.json').read_text())
    target = doc['command']['target_index']
    with np.load(folder / 'motion.npz') as file:
        motion = {key: file[key] for key in ('time_s', 'body_poses_xyz_wxyz', 'tick_joint_positions_rad', 'requested_joint_targets_rad')}
    frames, others = together(motion, doc['correction']['decision_tick'], target)
    if not others:
        return dict(along=[], clamped=[], told=None)
    pile = load_pile(D / 'piles' / doc['pile_id'])
    looks = [frames[k] for k in np.unique(np.linspace(0, len(frames) - 1, second_piece.LOOKS).round().astype(int))]
    at = lambda frame: min(len(motion['tick_joint_positions_rad']) - 1, round(float(motion['time_s'][frame]) / DT))
    touched, told = set(), 0
    for frame in looks:
        tick = at(frame)
        joints = motion['tick_joint_positions_rad'][tick].astype(float)
        scene = planner.Scene(pile.part_bytes, motion['body_poses_xyz_wxyz'][frame].astype(float), [tuple(wall) for wall in doc['static_boxes']])
        world = build_world(elsewhere.posed(arm, joints).robot, scene.parts, scene.poses, scene.walls)
        order = motion['requested_joint_targets_rad'][min(tick, len(motion['requested_joint_targets_rad']) - 1)].astype(float)
        gravity, stiffness = world.arm_gravity_torque(order.tolist())
        order[:5] += np.asarray(gravity[:5]) / stiffness
        world.control(order.tolist())
        now = set()
        for _ in range(second_piece.TICKS):
            world.step(1)
            now |= set(grasping.arm_touches(world))
        touched |= now
        told += target in now
    late = [looks[k] for k in np.unique(np.linspace(0, len(looks) - 1, 3).astype(int))]
    gap = second_piece.finger_gap(arm, pile, motion['body_poses_xyz_wxyz'][late].astype(float), [motion['tick_joint_positions_rad'][at(frame)].astype(float) for frame in late], others)
    return dict(along=others, clamped=[k for k in others if k in touched], told=round(told / len(looks), 2), gap_mm=round(gap * 1e3, 2), from_s=round(float(motion['time_s'][frames[0]]), 2), frames=len(frames))


if __name__ == '__main__':
    out = Path(sys.argv[1])
    listed, root = (Path(sys.argv[2]), Path(sys.argv[3])) if len(sys.argv) > 2 else (L / 'answered-held.jsonl', L / 'answered/trajectories')
    gone = {json.loads(line).get('trajectory') for line in (L / 'withdrawn-held.jsonl').read_text().splitlines()}
    if len(sys.argv) > 2:  # A list of one's own is asked for in full.
        gone = set()
    done = {json.loads(line)['trajectory'] for line in out.read_text().splitlines()} if out.exists() else set()
    demo_recorder.engine(wheels=D / 'engine')
    arm, count = planner.Arm(str(D / 'robot' / ROBOT)), Counter()
    for row in map(json.loads, listed.read_text().splitlines()):
        if row['trajectory'] in done or row['trajectory'] in gone:
            continue
        try:
            found = study(arm, root / row['trajectory'])
            said = second_piece.verdict(found)
        except (RuntimeError, ValueError, KeyError) as error:
            found, said = dict(error=str(error)[:120]), 'unknown'
        count[row['command'], said] += 1
        with open(out, 'a') as file:
            file.write(json.dumps(dict(trajectory=row['trajectory'], command=row['command'], kind=row['kind'], source=row.get('source'), verdict=said, **found)) + '\n')
        if sum(count.values()) % 100 == 0:
            print(time.strftime('%H:%M:%S'), dict(count), flush=True)
    print('DONE', dict(count))
