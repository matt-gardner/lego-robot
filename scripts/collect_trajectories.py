"""Record scripted demonstrations on settled piles, evenly over commands and arm directions.

usage: collect_trajectories.py DATA OUT [--attempts N] [--workers 6] [--fewest-pieces 70] [--piles pile_1631 ...]

DATA holds piles, the catalog, robot files and the SFT view, and is only read.
Successful recordings go to OUT/trajectories, where OUT may be DATA itself.
Every attempt, including refusals and failures, is a line in the attempt log.
Piles held out for validation or evaluation are never used, except that --validation
records only on the piles reserved for new validation recordings. The pile alone decides
that a recording is validation data. With --goal it stops once every command has reached it.
"""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # One core per worker; must precede numpy.

import numpy as np

from so101 import arm_planner as planner
from so101.demo_recorder import ENGINE_SETTINGS, ENGINE_SHA256, engine, record
from so101.pile_state import load_pile
from so101.sft_view import HORIZON, SftView, continuous_ranges, current, held_sets, next_validation_piles, starts, upcoming_piles
from so101.trajectory_data import iter_trajectories, load_trajectory, policy_rows, save_trajectory

COMMANDS = ('view', 'grasp', 'push', 'place')
ROBOT = 'robot-6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176.json'
DIRECTIONS, DISTANCES = 6, 3
SEARCH_SECONDS = 180  # Planning budget per attempt; dense piles take the longest.
BLOCKED_TRIES = 6  # Targets whose way leads through other pieces before the shortest such way is taken after all.
TYPICAL_WINDOWS = dict(view=2, grasp=4, push=7, place=13)  # Non-overlapping training windows in one recording.


def cell_range(low, high, count, index):
    width = (high - low) / count
    return low + index * width, low + (index + 1) * width


@lru_cache(maxsize=1)
def code_version():
    """Commit this worker runs. Workers keep the code they started with, so each asks once, at its first attempt."""
    result = subprocess.run(['git', '-C', str(Path(__file__).parent), 'rev-parse', '--short=8', 'HEAD'], capture_output=True, text=True)
    return result.stdout.strip() or None


@lru_cache(maxsize=1)
def load_arm(path):
    engine(wheels=Path(path).parents[1] / 'engine')
    return planner.Arm(path)


def attempt(data, out, pile_id, command, cell, used, seed):
    """Find one feasible piece and placement in this reach cell, then record it."""
    started, rng = time.time(), np.random.default_rng(seed)
    row = dict(pile=pile_id, command=command, cell=cell, seed=seed, engine_sha256=ENGINE_SHA256, engine_settings=ENGINE_SETTINGS, code=code_version())
    arm, pile = load_arm(str(data / 'robot' / ROBOT)), load_pile(data / 'piles' / pile_id)
    walls = [(centre, half) for centre, half, *_ in pile.static_boxes]
    refused, tried = Counter(), 0
    resting = planner.Scene(pile.part_bytes, pile.poses, [])
    targets = [i for i in planner.target_order(resting.clouds, command, rng) if i not in used]
    if command == 'push':
        targets = [i for i in targets if not planner.covered(resting, i)]
    chosen, blocked, shortest = None, 0, math.inf
    while targets and time.time() - started < SEARCH_SECONDS:
        target = targets[tried % len(targets)]
        tried += 1
        azimuth = rng.uniform(*cell_range(-planner.AZIMUTH, planner.AZIMUTH, DIRECTIONS, cell[0]))
        radius = rng.uniform(*cell_range(*planner.REACH, DISTANCES, cell[1]))
        for turn in rng.uniform(-math.pi, math.pi, 30):  # Turn the pile until it leaves the robot base free.
            scene = planner.place_scene(pile.part_bytes, pile.poses, walls, target, azimuth, radius, turn)
            if planner.base_is_clear(arm, scene):
                break
        else:
            refused['pile overlaps the robot base'] += 1
            continue
        try:
            plan = planner.PLANNERS[command](arm, scene, target, rng)
        except planner.NoPlan as error:
            refused[str(error)] += 1
            continue
        found = target, scene, plan, dict(target_azimuth_rad=azimuth, target_radius_m=radius, pile_turn_rad=turn, pieces_above=planner.covered(scene, target))
        distance = np.linalg.norm(np.subtract(plan['goal'], scene.centre(target)[:2])) if 'blocked' in plan else 0.
        if chosen is None or not plan.get('blocked') or distance < shortest:
            chosen, shortest = found, distance
        if not plan.get('blocked'):
            break
        blocked += 1  # Other pieces are in the way: see whether another target has a free one, or else a shorter one.
        if blocked == BLOCKED_TRIES:
            break
    if chosen:
        target, scene, plan, placement = chosen
        row.update(target=target, part=pile.part_ids[target], pieces=len(pile.poses), plan_s=time.time() - started, **placement)
        if 'goal' in plan:
            row.update(goal_distance_mm=float(np.linalg.norm(np.asarray(plan['goal']) - scene.centre(target)[:2]) * 1e3), goal_gap_mm=plan['goal_gap'] * 1e3)
        if 'blocked' in plan:
            row.update(blocked=plan['blocked'])
        timing = {}
        doc, channels, report = record(arm, pile, scene, command, target, plan, placement, timing)
        row.update(timing=timing, success=doc['success'], outcome=report, observations=len(channels['time_s']),
                   pan_range_rad=[float(f(channels['joint_positions_rad'][:, 0])) for f in (np.min, np.max)])
        if doc['success']:
            folder = save_trajectory(out / 'trajectories', doc, channels)
            row.update(folder=str(folder), windows=training_windows(load_trajectory(folder)))
    return dict(row, refused=dict(refused), seconds=time.time() - started)


def training_windows(trajectory):
    """Non-overlapping windows this recording gives one training pass, without waits or a shared pickup."""
    count = 0
    for low, high in continuous_ranges(trajectory):
        following = 0
        for start in starts(policy_rows(trajectory, low, high)):
            if start >= following:
                count, following = count + 1, start + HORIZON
    return count


def reserved_piles(data):
    """Validation and evaluation piles from the current SFT view."""
    report = SftView(data / 'sft/revisions' / current(data / 'sft')).report
    names = {key.split('/')[0] for key in report['validation_segments']} | set(report.get('validation_piles', {}))
    coming = upcoming_piles(data / 'sft')
    return names | set(coming), {row['pile_sha256'] for row in report['reserved_entries']} | set(coming.values())


def validation_piles(data, held_set=None):
    """Piles whose new recordings become validation data. While the set is closed they wait on disk for it to open.

    With ``held_set`` these are the piles of that future set only.
    """
    if held_set:
        if held_set not in (sets := held_sets(data / 'sft')):
            raise SystemExit(f'no held set {held_set!r}; there are {sorted(sets)}')
        return sets[held_set]
    report = SftView(data / 'sft/revisions' / current(data / 'sft')).report
    piles = {**report.get('validation_piles', {}), **next_validation_piles(data / 'sft')}
    if not piles:
        raise SystemExit('no piles are reserved for validation recordings')
    return piles


def usable_piles(data, requested, fewest=1, most=10 ** 9, validation=False, held_set=None):
    if validation:
        reserved = validation_piles(data, held_set)
        if other := set(requested or ()) - set(reserved):
            raise SystemExit(f'not reserved for validation: {sorted(other)}')
        piles = {name: load_pile(data / 'piles' / name) for name in requested or sorted(reserved)}
        if changed := [name for name, pile in piles.items() if pile.sha256 != reserved[name]]:
            raise SystemExit(f'changed since they were reserved: {changed}')
        return [name for name, pile in piles.items() if fewest <= len(pile.poses) <= most]
    names, hashes = reserved_piles(data)
    chosen = requested or sorted(path.name for path in (data / 'piles').glob('pile_*'))
    if blocked := names & set(requested or ()):
        raise SystemExit(f'reserved for evaluation: {sorted(blocked)}')
    piles = {name: load_pile(data / 'piles' / name) for name in chosen if name not in names}
    usable = [name for name, pile in piles.items() if pile.sha256 not in hashes and fewest <= len(pile.poses) <= most]
    if requested and len(usable) != len(requested):
        raise SystemExit('a requested pile is reserved for evaluation or outside the size range')
    return usable


def guarded(*job):
    """One attempt; an unexpected error is logged as its outcome instead of ending the collection."""
    try:
        return attempt(*job)
    except Exception as error:
        return dict(pile=job[2], command=job[3], cell=job[4], seed=job[6], error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-1500:])


def next_command(mix, begun, rng):
    """The command furthest behind its share of the attempts begun so far."""
    return min(mix, key=lambda name: ((begun[name] + 1) / mix[name], rng.random()))


def share(text):
    name, _, weight = text.partition('=')
    if name not in COMMANDS or not float(weight or 0) > 0:
        raise argparse.ArgumentTypeError(f'expected one of {COMMANDS} with a positive share, such as push=4')
    return name, float(weight)


def failures(log):
    """Failed attempts per pile and command in an attempt log."""
    rows = map(json.loads, log.read_text().splitlines()) if log.exists() else ()
    return Counter((row['pile'], row['command']) for row in rows if not row.get('success'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--attempts', type=int, help='default: keep going until stopped')
    parser.add_argument('--log', type=Path, help='attempt log; default OUT/attempts.jsonl')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--piles', nargs='*')
    parser.add_argument('--commands', nargs='+', choices=COMMANDS, default=COMMANDS)
    parser.add_argument('--fewest-pieces', type=int, default=1)
    parser.add_argument('--most-pieces', type=int, default=10 ** 9)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--goal', type=int, default=0, help='recordings of each command to reach before balancing training windows')
    parser.add_argument('--mix', nargs='+', type=share, help='share of attempts per command, such as push=4 view=1; replaces --commands, --goal and balancing')
    parser.add_argument('--validation', action='store_true', help='record validation data on the piles reserved for it, and on no others')
    parser.add_argument('--set', dest='held_set', help='with --validation: record on this future set from validation_piles.py instead')
    args = parser.parse_args()
    if args.out.resolve() != args.data.resolve():
        args.out.mkdir(parents=True, exist_ok=True)
        for name in ('piles', 'catalog', 'robot', '.rust-pile-flat-index.json'):  # The writer checks each pile's hash.
            if not (args.out / name).exists():
                (args.out / name).symlink_to((args.data / name).resolve())
    context, rng = multiprocessing.get_context('spawn'), np.random.default_rng(args.seed)
    with ProcessPoolExecutor(1, mp_context=context) as scan:  # Reading every pile leaves about 1 GB behind in the process.
        piles = scan.submit(usable_piles, args.data, args.piles, args.fewest_pieces, args.most_pieces, args.validation, args.held_set).result()
    held = reserved_piles(args.data)[0] - (set(piles) if args.validation else set())
    done, failed, used, windows, saved, chosen = Counter(), Counter(), {}, Counter(), Counter(), set(piles)
    for trajectory in iter_trajectories(args.out / 'trajectories'):
        doc, command, placement = trajectory.doc, trajectory.command, trajectory.doc.get('placement')
        used.setdefault((doc['pile_id'], command['phrase']), set()).add(command['target_index'])
        if doc['success'] and not doc['sft_exclusion'] and doc['pile_id'] not in held and 'applied_joint_targets_rad' in trajectory:
            windows[command['phrase']] += training_windows(trajectory)
            if placement and doc['pile_id'] in chosen:
                saved[command['phrase']] += 1
                done[command['phrase'], *cell_of(placement)] += 1
    print('training windows at start', dict(windows), 'recorded on these piles', dict(saved), flush=True)
    log_path = args.log or args.out / 'attempts.jsonl'
    missed = failures(log_path)  # A pile that failed waits its turn like one that succeeded, or hard piles would keep coming back.
    log = log_path.open('a')
    pending, errors, started, begun = {}, 0, 0, Counter()

    def more():
        reached = args.validation and args.goal and all(saved[name] >= args.goal for name in args.commands)
        return errors < 5 and (args.attempts is None or started < args.attempts) and not reached

    with ProcessPoolExecutor(args.workers, mp_context=context, max_tasks_per_child=5) as pool:  # Fresh workers keep memory flat.
        while more() or pending:
            while more() and len(pending) < args.workers:
                # The command with the fewest training windows, then its least covered direction. Failures count a
                # little, so a hard direction gets extra attempts without taking all of them.
                running = Counter(cell for cell, _ in pending.values())
                ahead = Counter()
                for (name, *_), count in running.items():
                    ahead[name] += count * TYPICAL_WINDOWS[name]
                command = min(args.commands, key=lambda name: windows[name] + ahead[name])
                short = [name for name in args.commands if saved[name] < args.goal]
                if short:  # First reach the goal for every command; about half the attempts in progress will succeed.
                    command = min(short, key=lambda name: (saved[name] + .5 * sum(n for cell, n in running.items() if cell[0] == name), rng.random()))
                if args.mix:
                    command = next_command(dict(args.mix), begun, rng)
                begun[command] += 1
                cell = min(((command, a, r) for a in range(DIRECTIONS) for r in range(DISTANCES)),
                           key=lambda c: (done[c] + running[c] + .3 * failed[c], rng.random()))
                busy = {name for _, name in pending.values()}
                free = [name for name in piles if name not in busy] or piles
                pile = min(rng.permutation(free)[:50], key=lambda name: len(used.get((name, command), ())) + missed[name, command])
                future = pool.submit(guarded, args.data, args.out, str(pile), command, list(cell[1:]), used.get((pile, command), set()), int(rng.integers(2 ** 31)))
                pending[future] = cell, str(pile)
                started += 1
            for future in wait(pending, return_when=FIRST_COMPLETED).done:
                cell, _ = pending.pop(future)
                row = dict(future.result(), finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
                errors = errors + 1 if 'error' in row else 0  # Five in a row means something is broken.
                if row.get('success'):
                    done[cell] += 1
                    saved[cell[0]] += 1
                    windows[cell[0]] += row['windows']
                    used.setdefault((row['pile'], row['command']), set()).add(row['target'])
                else:
                    failed[cell] += 1
                    missed[row['pile'], row['command']] += 1
                log.write(json.dumps(row) + '\n')
                log.flush()
    print('training windows at end', dict(windows))
    return errors >= 5


def cell_of(placement):
    azimuth = (placement['target_azimuth_rad'] + planner.AZIMUTH) / (2 * planner.AZIMUTH) * DIRECTIONS
    radius = (placement['target_radius_m'] - planner.REACH[0]) / (planner.REACH[1] - planner.REACH[0]) * DISTANCES
    return min(int(azimuth), DIRECTIONS - 1), min(int(radius), DISTANCES - 1)


if __name__ == '__main__':
    sys.exit(main())
