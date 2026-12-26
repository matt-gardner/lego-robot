"""Starts for policy attempts from recordings that the planner made: new pieces and goals where recorded demonstrations run out.

usage: planner_starts.py DATA OUT SET... [--commands place push] [--count 100] [--seed 1] [--not-again STARTS.json ...]

A correction (docs/PLANNER_CORRECTIONS.md) is a whole recording: from the settled pile to a success under the recorder's
own check. scripts/serve_episodes.py can therefore start at any of its moments, and the recording itself proves that its
command can be done from there, also from rest. SETs are folders with ``trajectories``, or published lists.

OUT/data is made once and grows: a data folder with everything of DATA and, beside its recordings, the ones used here. The
server and all tools that look up an attempt's recording take it in place of DATA. OUT/NAME.json lists the starts. They
are for collecting corrections on training piles only, never for a score: policies have been trained on these recordings.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101.demo_recorder import DT
from so101.grasp_continuation import move_hand
from so101.policy_trial import OFFSET_S, start_tick
from so101.trajectory_data import load_trajectory

SOURCE = 'planner recording'
REST_S = .534  # The first camera frame after the pile has settled; attempts at whole recordings start there.
APART = .015  # Metres between a new goal and the recorded ones.
WHOLE, EARLY, SHIFTED = .5, .6, .5  # Shares: starts from rest; of the others, before the piece is touched; of those, with the hand put wrong.
SHIFT, TURN, CLEAR = (.005, .04), (15., 60.), .06  # Metres, degrees, and metres above the table below which a hand between pieces is not shifted.
FREE = ('approach', 'move')
LAST = dict(view='view', place='release', push='push', grasp='close')  # Until this phase begins (a push: ends) something is left to do.
TOUCHES = dict(view='view', place='close', push='push', grasp='close')


def asked_before(data):
    """``{(pile, command, piece): [goal]}`` of the recorded demonstrations."""
    asked = defaultdict(list)
    for path in (data / 'trajectories').glob('*/*/trajectory.json'):
        doc = json.loads(path.read_bytes())
        command = doc['command']
        asked[doc['pile_id'], command['phrase'], command['target_index']].append(command['goal_xy'])
    return asked


def novelty(asked, pile, command):
    """0: nobody has recorded this command for this piece. 1: only for goals elsewhere. 2: as recorded."""
    goals = asked.get((pile, command['phrase'], command['target_index']))
    if goals is None:
        return 0
    return int(command['goal_xy'] is None or any(math.dist(command['goal_xy'], goal) < APART for goal in goals)) + 1


def candidates(data, sets, commands, asked):
    """``{command: [(novelty, folder, doc)]}`` of all successful corrections in ``sets``, none on a reserved pile."""
    names, hashes = reserved_piles(data)
    found, seen = {command: [] for command in commands}, set()
    for folder in sets:
        for path in sorted((folder / 'trajectories').glob('*/*/trajectory.json')):
            doc = json.loads(path.read_bytes())
            if doc['pile_id'] in names or doc['pile_sha256'] in hashes or doc.get('correction', {}).get('use'):
                raise SystemExit(f'not for training: {path.parent}')
            if 'correction' not in doc or not doc['success'] or doc['sft_exclusion'] or doc['robot_sha256'] != ROBOT[6:70]:
                continue
            if doc['command']['phrase'] in found and doc['trajectory_id'] not in seen:
                seen.add(doc['trajectory_id'])
                found[doc['command']['phrase']].append((novelty(asked, doc['pile_id'], doc['command']), path.parent.resolve(), doc))
    return found


def moment(phases, tick):
    """``late`` for PolicyTrial at this observation tick."""
    begins = np.flatnonzero(np.r_[True, phases[1:] != phases[:-1]])
    begin, phase = begins[begins <= tick][-1], str(phases[tick])
    return dict(phase=phase, offset_s=round(float((tick - begin) * DT), 6), occurrence=int((phases[begins[begins < begin]] == phase).sum()))


def choose_moment(recording, rng, whole, early):
    """The tick of a start, or None if the recording has none of this kind."""
    ticks, phases, command = recording.observation_ticks, recording['tick_phase'], recording.command['phrase']
    rest = int(ticks[np.abs(ticks - REST_S / DT).argmin()])
    if whole:
        return rest
    touches, last = np.flatnonzero(phases == TOUCHES[command]), np.flatnonzero(phases == LAST[command])
    if not len(touches) or not len(last):
        return None
    first, end = int(touches[0]), int(last[-1] if command == 'push' else last[0])
    # Half a second is left free after rest and before the end, and the takeover itself, whose question has an answer, too.
    begin, end = (rest + 250, first) if early else (first, end)
    taken = recording.doc['correction']['decision_tick']
    usable = ticks[(ticks > begin) & (ticks < end - 250) & (np.abs(ticks - taken) > 100)]
    return int(rng.choice(usable)) if len(usable) else None


def put_wrong(arm, recording, tick, rng):
    """``(joint_offset, millimetres, degrees)`` that shifts the hand and turns it about its own axis, or None where it is low between pieces."""
    phases, joints = recording['tick_phase'], recording['requested_joint_targets_rad'][tick - 1]
    blend = round(OFFSET_S / DT)
    height = min(arm.site(q)[2] for q in recording['tick_joint_positions_rad'][tick - blend:tick + 1:25]) - planner.TABLE_Z
    if str(phases[tick]) not in FREE or height < CLEAR:
        return None
    angle, shift, turn = rng.uniform(0, 2 * math.pi), rng.uniform(*SHIFT), rng.uniform(*TURN) * rng.choice((-1, 1))
    moved = move_hand(arm, joints, np.array([math.cos(angle) * shift, math.sin(angle) * shift, rng.uniform(0., .02)]))
    if moved is None:
        return None
    limits = np.asarray(arm.world.arm_limits(), float)
    moved = np.r_[moved, joints[5]]
    moved[4] = joints[4] + math.radians(turn)
    if (moved < limits[:, 0]).any() or (moved > limits[:, 1]).any():
        return None
    return (moved - joints).tolist(), shift * 1e3, turn


def start_from(arm, data, folder, doc, new, rng):
    """One entry of the list, or None if this recording offers no such start."""
    recording = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot')
    whole, early = rng.random() < WHOLE, rng.random() < EARLY
    tick = choose_moment(recording, rng, whole, early)
    if tick is None:
        return None
    late, shift, turn = moment(recording['tick_phase'], tick), 0., 0.
    if start_tick(recording, **late) != tick:
        raise RuntimeError(f'{folder}: tick {tick} is not {late}')
    if not whole and early and rng.random() < SHIFTED and (wrong := put_wrong(arm, recording, tick, rng)):
        late['joint_offset'], shift, turn = wrong
    command = doc['command']
    return dict(command=command['phrase'], kind='whole' if whole else 'late', phase=late['phase'], start_s=tick * DT, recording_left_s=(len(recording['tick_phase']) - tick) * DT,
                beside_mm=round(shift, 1), turned_deg=round(turn, 1), trajectory=f"{doc['pile_id']}/{doc['trajectory_id']}", recording_id=doc['recording_id'], late=late,
                pieces=len(recording.pile.part_bytes), target=command['target_index'], goal=command['goal_xy'], turn_left_deg=None, source=SOURCE, for_score=False,
                asks=('a piece never recorded for this command', 'a goal away from the recorded ones', 'as recorded')[new])


def choose(arm, data, rows, count, used, rng):
    """``count`` starts, the newest questions first, each pile and piece once, and every pile once before any twice."""
    chosen, order = [], sorted(rng.permutation(len(rows)), key=lambda i: rows[i][0])
    while order:
        piles, later = set(), []
        for i in order:
            new, folder, doc = rows[i]
            pile, key = doc['pile_id'], (doc['pile_id'], doc['command']['target_index'])
            if key in used:
                continue
            if pile in piles:
                later.append(i)
                continue
            if start := start_from(arm, data, folder, doc, new, rng):
                chosen.append((start, folder))
                used.add(key)
                piles.add(pile)
                if len(chosen) == count:
                    return chosen
        order = later
    return chosen


def link(data, out, chosen, recordings=True):
    """Make or extend OUT/data, with DATA's own ``recordings`` or without. All links are relative, so that they hold wherever the common folder is mounted."""
    place = out / 'data'
    place.mkdir(parents=True, exist_ok=True)
    for path in data.iterdir():
        if path.name != 'trajectories' and not (place / path.name).is_symlink():
            (place / path.name).symlink_to(os.path.relpath(path, place))
    for path in [*((data / 'trajectories').glob('*/*') if recordings else ()), *(folder for _, folder in chosen)]:
        there = place / 'trajectories' / path.parent.name / path.name
        if not there.is_symlink() and (path / 'trajectory.json').exists():
            there.parent.mkdir(parents=True, exist_ok=True)
            there.symlink_to(os.path.relpath(path, there.parent))
    return place


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('sets', type=Path, nargs='+')
    parser.add_argument('--name', required=True, help='of the list')
    parser.add_argument('--commands', nargs='+', choices=tuple(LAST), default=['view', 'place', 'push'])
    parser.add_argument('--count', type=int, default=100, help='starts of each command')
    parser.add_argument('--first', type=int, default=5000, help='number of the first start')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--not-again', type=Path, nargs='+', default=[], help='lists whose piles and pieces are not used again')
    args = parser.parse_args()
    listed = args.out / f'{args.name}.json'
    if listed.exists():
        raise SystemExit(f'{listed} is there already')
    used = {(row['trajectory'].split('/')[0], row['target']) for path in args.not_again for row in json.loads(path.read_text())}
    arm, rng = planner.Arm(str(args.data / 'robot' / ROBOT)), np.random.default_rng(args.seed)
    found = candidates(args.data, args.sets, args.commands, asked_before(args.data))
    chosen = [row for command in args.commands for row in choose(arm, args.data, found[command], args.count, used, rng)]
    link(args.data, args.out, chosen)
    order = rng.permutation(len(chosen))  # Commands mixed, so that a run cut short has some of each.
    rows = [dict(name=f'n{args.first + i}a', place=args.first + i, **chosen[k][0]) for i, k in enumerate(order)]
    partial = listed.with_suffix('.partial')
    partial.write_text(json.dumps(rows, indent=1) + '\n')
    partial.rename(listed)
    for key in ('kind', 'asks', 'phase'):
        print({f'{command} {value}': number for (command, value), number in sorted(Counter((row['command'], row[key]) for row in rows).items())})
    print(len(rows), 'starts,', len({row['trajectory'].split('/')[0] for row in rows}), 'piles,', sum('joint_offset' in row['late'] for row in rows), 'with the hand put wrong')


if __name__ == '__main__':
    sys.exit(main())
