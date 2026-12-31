"""The panel of standing hands on guard piles, for measuring only. usage: panel_pick.py DATA MADE_FOLDER... --to other-commands/guard-stand-N/before-lift [--most 50]

From what down_scenes.py and side_scenes.py --panel made: answers whose hand is, at the decision, under 30 mm beside and 35 mm over the told piece's origin (a2941810's rule of 31 Dec for standing hands), jaws open. At most two a piece,
all pieces once before any twice. Copies them with EVALUATION-ONLY.txt beside; every recording must say ``correction.use = evaluation only`` and lie on a guard pile. Never writes CLOSED.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import new_starts  # First: sets thread counts before numpy.
import numpy as np

from guard import guard_piles
from so101.trajectory_data import load_trajectory

BESIDE, OVER, SHUT = .030, .035, -.1

parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('made', type=Path, nargs='+')
parser.add_argument('--to', type=Path, required=True)
parser.add_argument('--most', type=int, default=50)
args = parser.parse_args()
arm, guards, near, seen = new_starts.begin(args.data), guard_piles(args.data), [], Counter()
for folder in args.made:
    for path in sorted((folder / 'all/trajectories').glob('*/traj_*/trajectory.json')):
        doc = json.loads(path.read_text())
        entry = doc['correction']
        assert doc['pile_id'] in guards and entry['use'] == 'evaluation only', path
        recording = load_trajectory(path.parent, piles=args.data / 'piles', robots=args.data / 'robot')
        tick, target = entry['decision_tick'], recording.command['target_index']
        frame = int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
        joints, piece = recording['tick_joint_positions_rad'][tick].astype(float), recording['body_poses_xyz_wxyz'][frame, target, :3].astype(float)
        hand = arm.site(joints)[:3]
        beside, over = float(np.linalg.norm(hand[:2] - piece[:2])), float(hand[2] - piece[2])
        seen['made'] += 1
        if beside < BESIDE and over < OVER and joints[5] >= SHUT:
            near.append((doc['pile_id'], target, doc['recording_id'], path.parent, folder.name, entry['side']['place'], beside * 1e3, over * 1e3))
rng, turn, chosen = np.random.default_rng(1), Counter(), []
for k in rng.permutation(len(near)):
    turn[near[k][:2]] += 1
    if turn[near[k][:2]] <= 2:
        chosen.append((turn[near[k][:2]], near[k]))
chosen = [row for _, row in sorted(chosen, key=lambda pair: ('down' not in pair[1][4], pair[0]))][:args.most]  # Hands on the way down first: they are the most in training and the fewest here.
args.to.mkdir(parents=True, exist_ok=True)
for name in ('piles', 'robot'):
    if not (args.to / name).exists():
        (args.to / name).symlink_to((args.data / name).resolve())
(args.to.parent / 'EVALUATION-ONLY.txt').write_text('Guard piles: for measuring only. Never train on these recordings; never write CLOSED here.\n')
for pile, _, _, path, *_ in chosen:
    if not (args.to / 'trajectories' / pile / path.name).exists():
        shutil.copytree(path, args.to / 'trajectories' / pile / path.name)
print(seen['made'], 'made;', len(near), 'stand at the piece;', len(chosen), 'taken, on', len({row[0] for row in chosen}), 'piles and', len({row[:2] for row in chosen}), 'pieces;', dict(Counter(row[4:6] for row in chosen)))
