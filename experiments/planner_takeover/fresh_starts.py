"""From-rest grasp tasks on piles that are never taught, each proven by one grasp of the planner from home. For measuring only.

usage: fresh_starts.py DATA PILES.txt OUT --name fresh [--each 3] [--first-seed N] [--processes 6] [--seed 1]     OUT/data like a data folder, OUT/STARTS.json, OUT/states/PILE.json with every piece tried; goes on where it stopped

Pieces come in random order, whatever they are and however they lie; only those with something right above them are passed over (counted). Every piece gets up to PLACES places of the pile with it at a random distance and direction, as in
recordings, and up to RUNS grasps in physics; one that lifts it is the proof. A piece without proof is counted, not replaced by looking for an easy one: the next in the random order comes. All piles must be ask-only.
"""
import argparse
from collections import Counter
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import zlib

import new_starts  # First: sets thread counts before numpy.
import numpy as np

from other_targets import reserved_piles
from rl_starts import ask_only
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import DT
from so101.pile_state import load_pile
from so101.policy_trial import start_tick
from so101.trajectory_data import load_trajectory, save_trajectory

PLACES, RUNS, MOST_TRIED, PIECE_S = 6, 3, 14, 400.
USE = 'evaluation only, never taught'


def one_pile(job):
    args, name = job
    path, rows, passed, began = args.out / 'states' / f'{name}.json', [], 0, time.process_time()
    try:
        arm, rng = new_starts.begin(args.data), np.random.default_rng([args.seed, zlib.crc32(name.encode())])
        demo_recorder.ATTEMPT_LIMIT = 200.
        pile = load_pile(args.data / 'piles' / name)
        walls, resting = [(centre, half) for centre, half, *_ in pile.static_boxes], planner.Scene(pile.part_bytes, pile.poses, [])
        for target in map(int, rng.permutation(len(pile.poses))):
            if sum(row['result'] == 'works' for row in rows) == args.each or len(rows) == MOST_TRIED:
                break
            if planner.covered(resting, target):
                passed += 1
                continue
            row, since, runs = dict(target=target, why=[], result='no answer'), time.process_time(), 0
            rows.append(row)
            for _ in range(PLACES):
                if runs == RUNS or time.process_time() - since > PIECE_S:
                    break
                for _ in range(30):
                    placement = dict(target_azimuth_rad=float(rng.uniform(-planner.AZIMUTH, planner.AZIMUTH)), target_radius_m=float(rng.uniform(*planner.REACH)), pile_turn_rad=float(rng.uniform(-math.pi, math.pi)))
                    scene = planner.place_scene(pile.part_bytes, pile.poses, walls, target, *placement.values())
                    if planner.base_is_clear(arm, scene):
                        break
                else:
                    row['why'].append('pile overlaps the base')
                    continue
                try:
                    plan = planner.PLANNERS['grasp'](arm, scene, target, rng)
                except planner.NoPlan as error:
                    row['why'].append(str(error))
                    continue
                runs += 1
                doc, channels, report = demo_recorder.record(arm, pile, scene, 'grasp', target, plan, dict(placement, pieces_above=0))
                if not doc['success']:
                    row['why'].append(str(report.get('failure') or 'not held')[:80])
                    continue
                doc['correction'] = dict(use=USE)
                row.update(result='works', saved=str(save_trajectory(args.out / 'data/trajectories', doc, channels, piles=args.data / 'piles')), runs=runs, radius_m=placement['target_radius_m'])
                break
            row['seconds'] = round(time.process_time() - since, 1)
    except Exception as error:
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc()))
    path.write_text(json.dumps(dict(pile=name, rows=rows, covered_passed=passed, seconds=round(time.process_time() - began, 1)), default=float, indent=1))
    return name, dict(Counter(row['result'][:60] for row in rows)), 'covered, passed over', passed, round(time.process_time() - began)


def listed(args, piles):
    starts, tried, why = [], Counter(), Counter()
    for name in piles:
        for row in json.loads((args.out / 'states' / f'{name}.json').read_text())['rows']:
            tried[row['result'][:40]] += 1
            if 'saved' not in row:
                why[(row.get('why') or ['?'])[-1][:50]] += 1
                continue
            folder = Path(row['saved'])
            recording = load_trajectory(folder, piles=args.data / 'piles', robots=args.data / 'robot')
            begins, closes, pieces = start_tick(recording, **new_starts.LATE), start_tick(recording, 'close'), len(recording.pile.poses)
            starts.append(dict(command='grasp', trajectory=f'{name}/{folder.name}', recording_id=recording.doc['recording_id'], pieces=pieces, target=row['target'], goal=None, use='evaluation', source='never taught, evaluation only',
                               task_group='grasp 80+' if pieces >= 80 else 'grasp 40-79' if pieces >= 40 else 'grasp under 40', number=0, recordings=str((args.out / 'data').relative_to(args.data.parent)), late=new_starts.LATE,
                               name=f'{args.name}-{len(starts):03d}', seed=args.first_seed + len(starts), before_s=round((closes - begins) * DT, 3), kind='whole', test_kind='whole',
                               open_rad=round(float(recording['requested_joint_targets_rad'][begins - 1][5]), 3), proven=True))
    (args.out / 'STARTS.json').write_text(json.dumps(starts, indent=1))
    print(len(starts), 'starts on', len({row['trajectory'].split('/')[0] for row in starts}), 'piles; pieces tried', dict(tried), '; last reason without answer', why.most_common(8), '; a pile', Counter(Counter(row['trajectory'].split('/')[0] for row in starts).values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('piles', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--name', required=True)
    parser.add_argument('--each', type=int, default=3)
    parser.add_argument('--first-seed', type=int, default=540000)
    parser.add_argument('--processes', type=int, default=6)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    piles, (names, hashes) = args.piles.read_text().split(), reserved_piles(args.data)
    assert all(ask_only(name) and name not in names and load_pile(args.data / 'piles' / name).sha256 not in hashes for name in piles), 'a pile that training may use, or a reserved one'
    for name in ('states', 'data/trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    for name in ('piles', 'robot', 'engine', 'catalog', 'collection-logs', 'sft', '.rust-pile-flat-index.json'):
        if not (args.out / 'data' / name).is_symlink():
            (args.out / 'data' / name).symlink_to(Path('../../../data') / name)
    (args.out / 'EVALUATION-ONLY.txt').write_text('Ask-only piles: for measuring only. Never train on these recordings, never correct plays from these starts.\n')
    todo = [name for name in piles if not (args.out / 'states' / f'{name}.json').exists()]
    print(len(piles), 'piles,', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=2) as pool:
        for row in pool.imap_unordered(one_pile, [(args, name) for name in todo], chunksize=1):
            print(*row, flush=True)
    demo_recorder.engine(wheels=args.data / 'engine')
    listed(args, piles)


if __name__ == '__main__':
    main()
