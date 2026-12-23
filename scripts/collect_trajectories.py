"""Record scripted demonstrations on settled piles, evenly over commands and arm directions.

usage: collect_trajectories.py DATA OUT --attempts N [--workers 6] [--piles pile_1631 ...]

DATA holds piles, the catalog, robot files and the SFT view, and is only read.
Successful recordings go to OUT/trajectories, where OUT may be DATA itself.
Every attempt, including refusals and failures, is a line in OUT/attempts.jsonl.
Piles held out for validation or evaluation are never used.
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
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # One core per worker; must precede numpy.

import numpy as np

from so101 import arm_planner as planner
from so101.demo_recorder import engine, record
from so101.pile_state import load_pile
from so101.sft_view import SftView, current
from so101.trajectory_data import iter_trajectories, save_trajectory

COMMANDS = ('view', 'grasp', 'push', 'place')
ROBOT = 'robot-6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176.json'
DIRECTIONS, DISTANCES = 6, 3
SEARCH_SECONDS = 180  # Planning budget per attempt; dense piles take the longest.


def cell_range(low, high, count, index):
    width = (high - low) / count
    return low + index * width, low + (index + 1) * width


@lru_cache(maxsize=1)
def load_arm(path):
    engine()
    return planner.Arm(path)


def attempt(data, out, pile_id, command, cell, used, seed):
    """Find one feasible piece and placement in this reach cell, then record it."""
    started, rng = time.time(), np.random.default_rng(seed)
    row = dict(pile=pile_id, command=command, cell=cell, seed=seed)
    arm, pile = load_arm(str(data / 'robot' / ROBOT)), load_pile(data / 'piles' / pile_id)
    walls = [(centre, half) for centre, half, *_ in pile.static_boxes]
    refused, tried = Counter(), 0
    targets = [int(i) for i in rng.permutation(len(pile.poses)) if int(i) not in used]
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
        placement = dict(target_azimuth_rad=azimuth, target_radius_m=radius, pile_turn_rad=turn, pieces_above=planner.covered(scene, target))
        row.update(target=target, part=pile.part_ids[target], pieces=len(pile.poses), plan_s=time.time() - started, **placement)
        doc, channels, report = record(arm, pile, scene, command, target, plan, placement)
        row.update(success=doc['success'], outcome=report, pan_range_rad=[float(f(channels['joint_positions_rad'][:, 0])) for f in (np.min, np.max)])
        if doc['success']:
            row['folder'] = str(save_trajectory(out / 'trajectories', doc, channels))
        break
    return dict(row, refused=dict(refused), seconds=time.time() - started)


def reserved_piles(data):
    """Validation and evaluation piles from the current SFT view."""
    report = SftView(data / 'sft/revisions' / current(data / 'sft')).report
    names = {key.split('/')[0] for key in report['validation_segments']}
    return names, {row['pile_sha256'] for row in report['reserved_entries']}


def usable_piles(data, requested, fewest=1, most=10 ** 9):
    names, hashes = reserved_piles(data)
    chosen = requested or sorted(path.name for path in (data / 'piles').glob('pile_*'))
    if blocked := names & set(requested or ()):
        raise SystemExit(f'reserved for evaluation: {sorted(blocked)}')
    piles = {name: load_pile(data / 'piles' / name) for name in chosen if name not in names}
    usable = [name for name, pile in piles.items() if pile.sha256 not in hashes and fewest <= len(pile.poses) <= most]
    if requested and len(usable) != len(requested):
        raise SystemExit('a requested pile is reserved for evaluation or outside the size range')
    return usable


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--attempts', type=int, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--piles', nargs='*')
    parser.add_argument('--fewest-pieces', type=int, default=1)
    parser.add_argument('--most-pieces', type=int, default=10 ** 9)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.out.resolve() != args.data.resolve():
        args.out.mkdir(parents=True, exist_ok=True)
        for name in ('piles', 'catalog', 'robot', '.rust-pile-flat-index.json'):  # The writer checks each pile's hash.
            if not (args.out / name).exists():
                (args.out / name).symlink_to((args.data / name).resolve())
    piles, rng = usable_piles(args.data, args.piles, args.fewest_pieces, args.most_pieces), np.random.default_rng(args.seed)
    done, tries, used = Counter(), Counter(), {}
    for trajectory in iter_trajectories(args.out / 'trajectories'):
        command, placement = trajectory.command, trajectory.doc.get('placement')
        used.setdefault((trajectory.doc['pile_id'], command['phrase']), set()).add(command['target_index'])
        if placement and trajectory.doc['success']:
            done[command['phrase'], *cell_of(placement)] += 1
    cells = [(c, a, r) for c in COMMANDS for a in range(DIRECTIONS) for r in range(DISTANCES)]
    log = (args.out / 'attempts.jsonl').open('a')
    pending, busy = {}, set()
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=context, max_tasks_per_child=20) as pool:
        started = 0
        while started < args.attempts or pending:
            while started < args.attempts and len(pending) < args.workers:
                # Fewest successes first, so hard directions get more attempts; ties go to the least tried.
                running = Counter(pending.values())
                cell = min(cells, key=lambda c: (done[c] + running[c], tries[c], rng.random()))
                free = [name for name in piles if (name, cell[0]) not in busy] or piles
                pile = min(rng.permutation(free)[:50], key=lambda name: len(used.get((name, cell[0]), ())))
                tries[cell] += 1
                future = pool.submit(attempt, args.data, args.out, str(pile), cell[0], list(cell[1:]), used.get((pile, cell[0]), set()), int(rng.integers(2 ** 31)))
                pending[future] = cell
                started += 1
            for future in wait(pending, return_when=FIRST_COMPLETED).done:
                cell = pending.pop(future)
                row = future.result()
                if row.get('success'):
                    done[cell] += 1
                    used.setdefault((row['pile'], row['command']), set()).add(row['target'])
                log.write(json.dumps(row) + '\n')
                log.flush()
    print(json.dumps({command: sum(n for cell, n in done.items() if cell[0] == command) for command in COMMANDS}))


def cell_of(placement):
    azimuth = (placement['target_azimuth_rad'] + planner.AZIMUTH) / (2 * planner.AZIMUTH) * DIRECTIONS
    radius = (placement['target_radius_m'] - planner.REACH[0]) / (planner.REACH[1] - planner.REACH[0]) * DISTANCES
    return min(int(azimuth), DIRECTIONS - 1), min(int(radius), DISTANCES - 1)


if __name__ == '__main__':
    main()
