"""How much farther is the next grasp that asks for another turn? usage: switch_gap.py DATA SET_FOLDER ... [--ids FILE ...]     at the decision of every recording in SET_FOLDER/trajectories, or only of those named in FILE

Cost as the planner compares grasps: metres to go plus 0.9 mm a degree of turn. "Another": the closing way at least 15 degrees apart. Prints one line a recording and a summary; ``left out``: whether stand_mass.py would leave the state out.
"""
import argparse
import json
from pathlib import Path

import new_starts  # First: sets thread counts before numpy.
import numpy as np

from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.trajectory_data import load_trajectory
from stand_mass import switches
from turn_data import TIE, signed, closing_way
from turned_near_piece import fitting

parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('sets', type=Path, nargs='+')
parser.add_argument('--ids', type=Path, nargs='*', default=[])
args = parser.parse_args()
arm, ids = new_starts.begin(args.data), {line for path in args.ids for line in path.read_text().split()}
for folder in args.sets:
    gaps, out, ties = [], 0, 0
    for path in sorted(folder.glob('trajectories/*/*/trajectory.json')):
        doc = json.loads(path.read_text())
        if ids and doc['recording_id'] not in ids:
            continue
        recording = load_trajectory(path.parent, piles=args.data / 'piles', robots=args.data / 'robot')
        tick, target = doc['correction']['decision_tick'], doc['command']['target_index']
        frame = int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
        joints, poses = recording['tick_joint_positions_rad'][tick].astype(float), recording['body_poses_xyz_wxyz'][frame].astype(float)
        hand, scene = arm.site(joints), planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes)
        fits = fitting(arm, scene, target, hand, joints)
        if not fits:
            print(doc['pile_id'], 'no grasp fits')
            continue
        now = closing_way(planner.rotation(hand[3:]))
        rows = sorted((float(np.linalg.norm(site - hand[:3]) + grasping.LEVER * grasping.turn_between(turn, hand[3:])) * 1e3, float(np.degrees(signed(now, way))), way) for site, turn, way in fits)
        cost, turn, way = rows[0]
        other = next((row for row in rows if abs(np.degrees(signed(way, row[2]))) >= 15), None)
        opposite = min((abs(row[1]) for row in rows if row[1] * turn < 0 and abs(np.degrees(signed(way, row[2]))) >= 15), default=180.)
        near, tie = switches(arm, joints, fits), opposite - abs(turn) < TIE
        out, ties = out + near, ties + tie
        gaps.append(np.inf if other is None else other[0] - cost)
        print(f"{doc['pile_id']} {len(poses):3d} pieces | nearest {cost:5.1f} mm, turn {turn:+6.1f} | " + ('no other turn fits' if other is None else f'next other turn {other[1]:+6.1f}: {other[0] - cost:5.1f} mm farther') + f" | left out: {'switch ' if near else ''}{'both ways round' if tie else ''}", flush=True)
    if gaps:
        gaps = np.array(gaps)
        print(f'== {folder.parent.name}: {len(gaps)}; no other turn {np.isinf(gaps).sum()}; under 5 mm {(gaps < 5).sum()}, under 10 {(gaps < 10).sum()}, under 20 {(gaps < 20).sum()}; median of the others {np.median(gaps[np.isfinite(gaps)]) if np.isfinite(gaps).any() else 0:.1f} mm; '
              f'switch {out}, both ways round {ties}', flush=True)
