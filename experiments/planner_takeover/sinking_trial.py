"""The same scenes answered once more with ``grasp_continuation.Sinking``: does a hand that has to turn come lower at once?

usage: sinking_trial.py DATA STATES_DIR... --out OUT [--scenes 12] [--above 25 60] [--processes 1] [--seed 1]

Takes scenes whose saved answers include one that turns by 15 degrees or more from ``--above`` millimetres over the piece, and answers all their hands again.
OUT gets states/NAME.json, with the old rows as ``before``, and all/trajectories.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import time
import traceback

import turn_data  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from guard import guard_piles
from so101 import arm_planner as planner
from so101 import demo_recorder


def redo(job):
    args, path = job
    old, began = json.loads(path.read_text()), time.time()
    out = args.out / 'states' / path.name
    if out.exists():
        return path.stem, 'done before'
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = turn_data.PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        rows = turn_data.three_hands(args, arm, {key: value for key, value in old.items() if key not in ('rows', 'seconds')})
    except Exception as error:
        rows = [dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc())]
    out.write_text(json.dumps(dict(old, rows=rows, before=old['rows'], seconds=round(time.time() - began, 1)), default=float, indent=1))
    return path.stem, [row['result'] for row in rows], round(time.time() - began)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('states', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scenes', type=int, default=12)
    parser.add_argument('--above', type=float, nargs=2, default=(25., 60.))
    parser.add_argument('--processes', type=int, default=1)
    parser.add_argument('--lists', type=Path, nargs='*', help='only scenes with a rolled hand in these published lists')
    parser.add_argument('--first', type=Path, help='little_way.py\'s file: the scenes it names come first')
    parser.add_argument('--not-in', type=Path, help='a STATES_DIR of this script whose scenes are done already')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    args.three = args.two = args.sinking = True
    args.small = args.evaluation = args.alone = False
    args.enough_s, args.corrections = 500., args.out / 'all'
    for name in ('states', 'all/trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    fits = []
    for path in sorted(path for folder in args.states for path in folder.glob('*.json')):
        doc = json.loads(path.read_text())
        rows = [row for row in doc['rows'] if row.get('saved')]
        if all('rolls_deg' in row for row in rows) and any(abs(row['rolls_deg']) >= 15 and args.above[0] <= row['hand_above_mm'] <= args.above[1] for row in rows) and any(abs(row['rolls_deg']) <= 8 for row in rows):
            fits.append(path)
    barred = guard_piles(args.data)
    fits = [path for path in fits if path.stem.split('-')[0] not in barred]
    if args.lists:
        named = {scene['scene'] for path in args.lists for scene in json.loads(path.read_text())['scenes'] if scene['recordings'][0]['turned'] == 'hand'}
        fits = [path for path in fits if path.stem in named]
    if args.not_in:
        fits = [path for path in fits if not (args.not_in / path.name).exists()]
    chosen = [fits[k] for k in np.random.default_rng(args.seed).permutation(len(fits))]
    if args.first:
        first = set(json.loads(args.first.read_text())['scenes'])
        chosen.sort(key=lambda path: path.stem not in first)
        print(sum(path.stem in first for path in chosen), 'of them first', flush=True)
    chosen = chosen[:args.scenes]
    print(len(fits), 'scenes fit,', len(chosen), 'taken', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=1) as pool:
        for done in pool.imap_unordered(redo, [(args, path) for path in chosen]):
            print(*done, flush=True)


if __name__ == '__main__':
    main()
