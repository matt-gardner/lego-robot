"""Starts for reinforcement learning: 2 to 3 s before a grasp closes its jaws. usage: rl_starts.py DATA OUT_DIR --rounds 6 7 8 --first-seed N [--count 200] [--seed 1] [--not STARTS.json ...] [--name rl]

Every row is a row of STARTS.json; ``late`` = {phase close, a negative offset_s, occurrence}. Training piles only: none of the barred, guard, reserved, held, validation or probe piles, nor of those that are only asked (sha256 of the name % 5 == 0).
What is wanted are starts from which the model sometimes succeeds, so three sources, by what the model did in the rounds' own attempts:
correction  a correction of one of the model's attempts (results/dagger-N, dagger-N-early): the start lies before the planner took over, so the model got there by itself. First those where the planner turns at most 45 degrees more
tried       the recording of a pile and piece the model tried: 0 success in 40 pieces or more; 1 lifted and lost, or closed within 10 mm and 25 degrees of a fitting grasp (crowded.py), or a success under 40
recording   any other recorded grasp, or the grasp of a place
At a start the jaws are open and the told piece lies as it did when the recording began. A pile comes at most twice, never twice with one piece, never twice in the first 64. OUT_DIR gets data/ (links) and STARTS.json, best first: two thirds with 40 pieces and more, grasps before places.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from collect_trajectories import reserved_piles
from guard import guard_piles
from so101.demo_recorder import DT
from so101 import grasp_continuation as grasping
from so101.policy_trial import start_tick
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
BEFORE, REST, EARLIEST_S = (2., 3.), 1e-3, 1.


def ask_only(pile):
    return int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0


def forbidden(data):
    names, hashes = reserved_piles(data)
    barred = set(json.loads(sorted((E / 'other-commands').glob('dagger-*/barred-piles.json'))[-1].read_text())['barred'])
    held = {pile for some in json.loads((data / 'sft/held_piles.json').read_text()).values() for pile in some}
    return set(names) | barred | held | guard_piles(data) | set(json.loads((E / 'results/unused-piles/probe.json').read_text())), hashes


def quality(line, measured):
    """How likely it is that several tries do not all end alike: 0 best, None: not wanted."""
    if line['success']:
        return 0 if line['pieces'] >= 40 else 1
    if measured is None:
        return None
    at = measured['close']
    near = at and at['level'] <= 10 and abs(at['turn']) <= 25 and abs(at['high']) <= 10
    return 1 if measured['lifted'] is not None or near else None


def row_of(folder, data, hashes, rng, own_until_close_s=None):
    """The start in one recording, or why there is none. ``own_until_close_s``: the policy itself drove until that long before the jaws close."""
    doc = json.loads((folder / 'trajectory.json').read_bytes())
    if doc['command']['phrase'] not in ('grasp', 'place') or not doc['success'] or doc['sft_exclusion'] and own_until_close_s is None or 'engine' not in doc or doc['pile_sha256'] in hashes:
        return 'recording'
    trajectory = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot')
    phases = trajectory['tick_phase']
    begins = np.flatnonzero((phases[1:] == 'close') & (phases[:-1] != 'close')) + 1
    if not len(begins):
        return 'no closing'
    occurrence = len(begins) - 1 if own_until_close_s is not None else 0
    least = BEFORE[0] if own_until_close_s is None else max(BEFORE[0], own_until_close_s)
    if least > BEFORE[1]:
        return 'planner drove longer'
    before = float(rng.uniform(least, BEFORE[1]))
    late = dict(phase='close', offset_s=-round(before, 3), occurrence=int(occurrence))
    if begins[occurrence] * DT - before < EARLIEST_S:
        return 'too early'
    tick, told = start_tick(trajectory, **late), trajectory['requested_joint_targets_rad'][:, 5]
    target = int(doc['command']['target_index'])
    now = int(np.searchsorted(trajectory.observation_ticks, tick, side='right')) - 1
    poses = trajectory['body_poses_xyz_wxyz'][:, target].astype(float)
    if told[tick - 1] < grasping.SHUT + .07:  # Clearly open; the least opening for a grasp lies above.
        return 'jaws shut'
    first = int(np.searchsorted(trajectory['time_s'], .5))
    if np.abs(poses[now, :3] - poses[first, :3]).max() > REST:
        return 'piece moved'
    return dict(command=doc['command']['phrase'], trajectory=f'{folder.parent.name}/{folder.name}', recording_id=doc['recording_id'], pieces=len(trajectory.parts), target=target, goal=trajectory.command.get('goal_xy'), use='training', kind='late', test_kind='late', late=late,
                folder=str(folder), open_rad=round(float(told[tick - 1]), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--rounds', type=int, nargs='+', required=True)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--not', type=Path, nargs='*', default=[], dest='without', help='lists whose pile and piece are left out')
    parser.add_argument('--first-seed', type=int, required=True)
    parser.add_argument('--name', default='rl')
    parser.add_argument('--first-number', type=int, default=0, help='of the names')
    parser.add_argument('--file', default='STARTS.json')
    parser.add_argument('--turn', nargs='+', default=['correction', 'tried', 'correction', 'tried', 'recording'], help='sources in turns')
    parser.add_argument('--small', type=int, default=3, help='every so many-th start has under 40 pieces')
    args = parser.parse_args()
    if (args.out / args.file).exists():
        parser.error(f'{args.file} is there already; a list that is handed over never changes')
    data, rng, (bad, hashes), rows, why = args.data, np.random.default_rng(args.seed), forbidden(args.data), [], Counter()
    without = {(row['trajectory'].split('/')[0], row['target']) for path in args.without for row in json.loads(path.read_text())}
    allowed = lambda pile: pile not in bad and not ask_only(pile)

    def add(source, folder, good, own=None, **more):
        found = row_of(Path(folder), data, hashes, rng, own)
        why[source, found if isinstance(found, str) else 'usable'] += 1
        if not isinstance(found, str):
            rows.append(dict(found, source=source, quality=good, **more))
        return not isinstance(found, str)

    for number in args.rounds:
        for results in (E / f'results/dagger-{number}', E / f'results/dagger-{number}-early'):
            if not (results / 'use.txt').exists():
                continue
            use = set((results / 'use.txt').read_text().split())
            for line in map(json.loads, (results / 'rows.jsonl').read_text().splitlines()):
                pile = Path(line['folder']).parent.name
                if line['id'] in use and allowed(pile):
                    turn = json.loads((results / 'frames.json').read_text()).get(line['id'], {}).get('turn', 90.)
                    add('correction', line['folder'], 0 if abs(turn) <= 45 else 2, line['closes_s'], corrects=dict(round=number, made=line['made'], planner_turns_deg=round(turn, 1), planner_closes_after_s=line['closes_s']))
        folder = E / f'other-commands/dagger-{number}'
        measured = {row['attempt']: row for row in map(json.loads, (E / f'results/crowded/rows-{number}.jsonl').read_text().splitlines())} if (E / f'results/crowded/rows-{number}.jsonl').exists() else {}
        for line in map(json.loads, (folder / 'attempts/attempts.jsonl').read_text().rpartition('\n')[0].splitlines()):
            good = quality(line, measured.get(line['attempt'])) if line['command'] in ('grasp', 'place') and line['kind'] == 'whole' and allowed(line['trajectory'].split('/')[0]) else None
            if good is None:
                continue
            places = [root / 'trajectories' / line['trajectory'] for root in (folder / 'data', data)]
            path = next((path for path in places if path.exists()), None)
            if path is None:
                why['tried', 'recording not found'] += 1
            else:
                add('tried', path.resolve(), good, tried=dict(round=number, attempt=line['attempt'], success=bool(line['success'])))
    known, spare = {row['trajectory'].split('/')[0] for row in rows}, round(args.count * args.turn.count('recording') / len(args.turn) * .75)
    sizes = {path.parent.name: len(json.loads(path.read_text())['plan']) for path in (data / 'piles').glob('pile_*/pile.json') if allowed(path.parent.name) and path.parent.name not in known and (data / 'trajectories' / path.parent.name).exists()} if spare else {}
    found = 0
    for pile in rng.permutation(sorted(pile for pile, size in sizes.items() if 25 <= size <= 110)):
        if found == spare:
            break
        for path in rng.permutation([str(path.parent) for path in sorted((data / 'trajectories' / pile).glob('traj_*/trajectory.json'))])[:6]:
            if add('recording', path, 1):
                found += 1
                break
    print('candidates:', {f'{a}: {b}': n for (a, b), n in sorted(why.items())})

    rng.shuffle(rows)
    rows.sort(key=lambda row: (row['command'] != 'grasp', row['quality']))
    chosen, taken = [], Counter()
    pairs = set(without)
    for k in range(args.count):
        crowded, source, most = k % args.small != args.small - 1, args.turn[k % len(args.turn)], 1 if k < 64 else 2
        free = [row for row in rows if (row['trajectory'].split('/')[0], row['target']) not in pairs and taken[row['trajectory'].split('/')[0]] < most]
        tests = (lambda row: row['source'] == source and (row['pieces'] >= 40) == crowded, lambda row: row['source'] != 'recording' and (row['pieces'] >= 40) == crowded, lambda row: (row['pieces'] >= 40) == crowded, lambda row: True)
        row = next((row for test in tests for row in free if test(row)), None)
        if row is None:
            break
        pile = row['trajectory'].split('/')[0]
        chosen.append(dict(row, name=f'{args.name}-{args.first_number + k:03d}', number=0, seed=args.first_seed + k))
        pairs.add((pile, row['target']))
        taken[pile] += 1

    links = args.out / 'data'
    (links / 'trajectories').mkdir(parents=True, exist_ok=True)
    for name in ('.rust-pile-flat-index.json', 'catalog', 'collection-logs', 'engine', 'piles', 'robot', 'sft'):
        (links / name).is_symlink() or (links / name).symlink_to(os.path.relpath(data / name, links))
    for row in chosen:
        place = links / 'trajectories' / row['trajectory']
        place.parent.mkdir(exist_ok=True)
        if not place.is_symlink():
            place.symlink_to(os.path.relpath(row.pop('folder'), place.parent))
        row.pop('folder', None)
        row['recordings'] = str(links.resolve().relative_to(E)) if links.resolve().is_relative_to(E) else str(links)
    (args.out / args.file).write_text(json.dumps(chosen, indent=1))
    for some, name in ((chosen[:64], 'first 64'), (chosen, 'all')):
        print(name, len(some), dict(Counter(row['source'] for row in some)), dict(Counter(row['command'] for row in some)), '40+', sum(row['pieces'] >= 40 for row in some), '80+', sum(row['pieces'] >= 80 for row in some), 'piles', len({row['trajectory'].split('/')[0] for row in some}),
              'quality', dict(Counter(row['quality'] for row in some)), 'tried with success', sum(row.get('tried', {}).get('success', False) for row in some), 'before s', np.percentile([-row['late']['offset_s'] for row in some], [0, 50, 100]).round(2).tolist(), 'jaws rad', np.percentile([row['open_rad'] for row in some], [0, 50, 100]).round(2).tolist())


if __name__ == '__main__':
    main()
