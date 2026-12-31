"""How wrong is the hand where the policy's jaws begin to shut and grip nothing? usage: first_closings.py DATA ROWS.jsonl OUT.jsonl

ROWS (from the training side): folder, attempt, target, time_s, joints_rad, piece_xyz_wxyz. For each the nearest grasp that the planner accepts in exactly that state of the pile, and hand minus grasp: millimetres along the way the jaws close, across it
and in height, degrees about the approach axis (-90 to 90) and in tilt. ``right`` as in stand_names.py: at most 15 mm level, 15 mm high and 5 degrees. ``meets``: whether jaws that shut right there would meet the piece at all.
"""
import json
import math
from pathlib import Path
import sys

import new_starts  # First: sets thread counts before numpy.
import numpy as np
from scipy.spatial import cKDTree

from own_attempts import failed
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.trajectory_data import load_trajectory
from turn_data import closing_way, signed

data, rows, out = Path(sys.argv[1]), [json.loads(line) for line in open(sys.argv[2])], Path(sys.argv[3])
arm, lines = new_starts.begin(data), {}
rows.sort(key=lambda row: row['folder'] != 'rest-n3')
with out.open('w') as file:
    for row in rows:
        folder = data.parent / 'other-commands' / row['folder'] / 'attempts'
        if row['folder'] not in lines:
            lines[row['folder']] = {line['attempt']: line for line in failed(folder)}
        line = lines[row['folder']][row['attempt']]
        starts = data.parent / 'other-commands/rl-starts-1/data/trajectories' / line['trajectory']  # Starts of play are proven recordings of their own.
        recording = load_trajectory(starts if starts.exists() else data / 'trajectories' / line['trajectory'], piles=data / 'piles', robots=data / 'robot')
        with np.load(folder / 'motion' / f"{row['attempt']}.npz") as motion:
            frame = int(np.abs(motion['time_s'] - row['time_s']).argmin())
            poses, joints = motion['body_poses_xyz_wxyz'][frame].astype(float), np.asarray(row['joints_rad'], float)
        apart = float(np.linalg.norm(poses[row['target'], :3] - row['piece_xyz_wxyz'][:3]))
        assert apart < .003, (row['attempt'], apart)
        scene, hand = planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes), arm.site(joints)
        obstacles, found, tried = grasping.Obstacles(scene, row['target']), None, 0
        for option in grasping.nearest_grasps(arm, scene, row['target'], hand, joints):
            tried += 1
            if (grasp := grasping.fit(arm, obstacles, option, joints)) is not None:
                found = option, grasp
                break
        meets = arm.contact(hand[:3], planner.rotation(hand[3:]), cKDTree(scene.clouds[row['target']]))
        result = dict({key: row[key] for key in ('folder', 'attempt', 'start', 'target', 'time_s', 'decision') if key in row}, pieces=len(poses), meets=meets is not None and bool(joints[5] >= meets - grasping.MEETS_STEP))
        if found is None:
            result.update(found=False, why='no graspable sides' if not tried else f'none of {tried} grasps fits: no room for fingers or arm')
        else:
            option, grasp = found
            way, off = closing_way(option[2]), hand[:3] - grasp['site']
            tilt = math.degrees(math.acos(float(np.clip(planner.rotation(hand[3:])[:, 2] @ option[2][:, 2], -1, 1))))
            turn = math.degrees(signed(way, closing_way(planner.rotation(hand[3:]))))
            level = float(np.linalg.norm(off[:2]))
            result.update(found=True, along_jaws_mm=round(float(off[:2] @ [math.cos(way), math.sin(way)]) * 1e3, 1), across_mm=round(float(off[:2] @ [-math.sin(way), math.cos(way)]) * 1e3, 1), height_mm=round(float(off[2]) * 1e3, 1),
                          turn_deg=round(turn, 1), tilt_deg=round(tilt, 1), level_mm=round(level * 1e3, 1), right=bool(level <= .015 and abs(off[2]) <= .015 and abs(turn) <= 5))
        file.write(json.dumps(result) + '\n')
        file.flush()
