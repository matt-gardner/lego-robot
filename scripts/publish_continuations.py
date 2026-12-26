"""Put what continue_commands.py has finished so far, from several of its folders, into one set that no longer changes.

usage: publish_continuations.py DATA TO SET...

A recording counts once its state's result is written, so the SETs may still be growing. TO is made anew and must not exist:
TO/trajectories links to the recordings, TO/COMMAND.txt lists their folders, and TO/summary.json counts them. Recordings
on validation or reserved piles, or marked "evaluation only", stop everything.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101.demo_recorder import DT
from so101.grasp_continuation import turn_between

ARMS, HALF_S = {}, 250  # Ticks.


def finished(folder):
    """``(state, row)`` of every recording that a written result names and that is still there."""
    for path in sorted((folder / 'states').glob('*.json')):
        result = json.loads(path.read_text())
        if result.get('validation'):
            raise SystemExit(f'evaluation states in {folder}')
        for state in result['states']:
            for row in state['rows']:
                if row.get('saved') and (Path(row['saved']) / 'trajectory.json').exists():
                    yield state, row


def gather(sets, names, hashes):
    """``{(pile, trajectory): (set, state id, row)}``. The same recording from two sets counts once."""
    found = {}
    for folder in sets:
        for state, row in finished(folder):
            place = Path(row['saved'])
            doc = json.loads((place / 'trajectory.json').read_text())
            if doc['pile_id'] in names or doc['pile_sha256'] in hashes or doc['correction'].get('use'):
                raise SystemExit(f'not for training: {place}')
            if not doc['success'] or doc['command']['phrase'] != row['command'] or doc['trajectory_id'] != place.name:
                raise SystemExit(f'the recording and its result differ: {place}')
            found.setdefault((doc['pile_id'], place.name), (f'{folder.parent.name}/{folder.name}', state['id'], row))
    return found


def motion(row):
    """What tells one motion from another: everything the arm was told, for which command, piece and goal."""
    with np.load(Path(row['saved']) / 'motion.npz') as file:
        told = np.round(file['requested_joint_targets_rad'], 6)
    pile = Path(row['saved']).parent.name
    return pile, row['command'], row['target'], None if row['goal'] is None else tuple(np.round(row['goal'], 5)), hashlib.sha256(np.ascontiguousarray(told).tobytes()).hexdigest()


def waits(data, row):
    """Whether in the first half second of this answer the hand and its piece move less than 2 mm, and the hand and the jaws turn less than 2 degrees."""
    arm = ARMS[data] = ARMS.get(data) or planner.Arm(str(data / 'robot' / ROBOT))
    folder = Path(row['saved'])
    tick = json.loads((folder / 'trajectory.json').read_text())['correction']['decision_tick']
    with np.load(folder / 'motion.npz') as motion:
        joints, times, pieces = motion['tick_joint_positions_rad'], motion['time_s'], motion['body_poses_xyz_wxyz'][:, row['target'], :3]
    end = min(tick + HALF_S, len(joints) - 1)
    here, there = arm.site(joints[tick]), arm.site(joints[end])
    was, now = (pieces[min(np.searchsorted(times, at * DT - 1e-6), len(pieces) - 1)] for at in (tick, end))
    return bool(max(np.linalg.norm(there[:3] - here[:3]), np.linalg.norm(now - was)) < .002 and max(turn_between(here[3:], there[3:]), abs(joints[end, 5] - joints[tick, 5])) < math.radians(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('to', type=Path)
    parser.add_argument('sets', type=Path, nargs='+')
    parser.add_argument('--kinds', choices=('as-recorded', 'others'), help='only answers that come down from rest above the piece, or only the others')
    parser.add_argument('--moving', action='store_true', help='leave out answers, except views, in whose first half second hardly anything moves: a policy carries out no more of them and would wait')
    parser.add_argument('--replaced', type=Path, nargs='+', default=[], help='sets that were made in place of single recordings (list_remade.py): leave those old ones out. Name them among the SETs as well')
    parser.add_argument('--without', type=Path, nargs='+', default=[], help='sets made by this script before: leave out what they have')
    parser.add_argument('--leave-out', type=Path, nargs='+', default=[], help='files with the ids of single recordings to leave out')
    args = parser.parse_args()
    found = gather(args.sets, *reserved_piles(args.data))
    if args.kinds:
        found = {key: value for key, value in found.items() if (value[2]['kind'] == 'as recorded') == (args.kinds == 'as-recorded')}
    for old in args.without:
        found = {key: value for key, value in found.items() if not (old / 'trajectories' / key[0] / key[1]).exists()}
    if args.replaced:
        gone = {old for new in args.replaced for old, entry in json.loads((new / 'replacements.json').read_text()).items() if 'kept' not in entry}
        found = {key: value for key, value in found.items() if key[1] not in gone}
    if args.leave_out:
        named = {name for path in args.leave_out for name in path.read_text().split()}
        found = {key: value for key, value in found.items() if key[1] not in named}
    if args.moving:
        aside = {key for key, (_, _, row) in found.items() if row['kind'] == 'let go' and row.get('from_goal_mm', {}).get('goal', 'below') != 'below'}  # Let go beside a goal that others from the same state are carried to: that would teach that the goal does not matter.
        seen, copies = {}, set()
        for key, (_, _, row) in found.items():
            if seen.setdefault(motion(row), key) != key:
                copies.add(key)
        dropped = dict(let_go_beside_the_goal=len(aside), copies=len(copies - aside))
        found = {key: value for key, value in found.items() if key not in aside | copies}
        still = {key: value for key, value in found.items() if value[2]['command'] != 'view' and waits(args.data, value[2])}
        found = {key: value for key, value in found.items() if key not in still}
    args.to.mkdir()
    for name in ('piles', 'robot', '.rust-pile-flat-index.json'):
        (args.to / name).symlink_to(os.path.relpath(args.data / name, args.to))
    for (pile, trajectory), (_, _, row) in found.items():
        link = args.to / 'trajectories' / pile / trajectory
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(row['saved'], link.parent))
    lists = {command: [row['saved'] for _, _, row in found.values() if row['command'] == command] for command in ('view', 'place', 'push', 'grasp')}
    for command, places in lists.items():
        (args.to / f'{command}.txt').write_text(''.join(f'{place}\n' for place in places))
    summary = dict(recordings=len(found), commands={command: len(places) for command, places in lists.items()}, piles=len({pile for pile, _ in found}),
                   states=len({state for _, state, _ in found.values()}), sets=dict(Counter(name for name, _, _ in found.values())),
                   **({'left_out_as_waiting': dict(Counter(f"{name} {row['kind']}" for name, _, row in still.values())), **dropped} if args.moving else {}))
    (args.to / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    sys.exit(main())
