"""The model wanted the other grasp: does the planner accept it as well? usage: twins.py DATA SET_FOLDER PILE ...     every grasp that fits at the decision, as hand turn from the hand (whole turn in space, so the half turn counts) and closing way"""
import json
from pathlib import Path
import sys

import new_starts  # First: sets thread counts before numpy.
import numpy as np

from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.trajectory_data import load_trajectory
from turn_data import closing_way, signed
from turned_near_piece import fitting

data, piles = Path(sys.argv[1]), sys.argv[3:]
arm = new_starts.begin(data)
for path in sorted(Path(sys.argv[2]).glob('trajectories/*/*/trajectory.json')):
    doc = json.loads(path.read_text())
    if doc['pile_id'] not in piles:
        continue
    recording = load_trajectory(path.parent, piles=data / 'piles', robots=data / 'robot')
    tick, target = doc['correction']['decision_tick'], doc['command']['target_index']
    frame = int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
    joints, poses = recording['tick_joint_positions_rad'][tick].astype(float), recording['body_poses_xyz_wxyz'][frame].astype(float)
    hand, scene = arm.site(joints), planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes)
    fits = fitting(arm, scene, target, hand, joints)
    x = lambda turn: np.degrees(np.arctan2(*(planner.rotation(turn)[:2, 0])[::-1]))  # Heading of the hand itself.
    heads = {}
    for site, turn, way in fits:
        heads.setdefault(int(round(((x(turn) - x(hand[3:]) + 180) % 360 - 180) / 5) * 5), []).append(np.linalg.norm(site - hand[:3]) * 1e3)
    print(doc['recording_id'][:9], doc['correction'].get('attempt', '')[-30:], {f'{turn:+d} deg': f'{len(near)} places, nearest {min(near):.0f} mm' for turn, near in sorted(heads.items())})
