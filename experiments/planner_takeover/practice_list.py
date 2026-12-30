"""Practice grasps from rest out of new_starts.py's proofs. usage: practice_list.py DATA GUESS.json OUT_DIR --name p4 --first-seed N [--count 60] [--large 36] [--between .22 .72]

GUESS from difficulty.py: chance of success of the present weights. Taken are the starts whose guess lies nearest to the middle of --between, --large of them on piles of 80 and more. Links the proofs into other-commands/rl-starts-1/data (they say themselves that they are never taught) and writes OUT_DIR/STARTS.json.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from new_starts import USE
from rl_distances import variants
from rl_starts import ask_only, forbidden
from rl_tasks import size
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('data', type=Path)
parser.add_argument('guess', type=Path)
parser.add_argument('out', type=Path)
parser.add_argument('--name', required=True)
parser.add_argument('--first-seed', type=int, required=True)
parser.add_argument('--count', type=int, default=60)
parser.add_argument('--large', type=int, default=36)
parser.add_argument('--between', type=float, nargs=2, default=(.22, .72))
parser.add_argument('--spread', action='store_true', help='instead of --between: drawn at random, as difficult as the piles are')
parser.add_argument('--tries', type=int, default=1, help='rows a task, with number 0, 1, ...; a whole round of tasks after the other')
parser.add_argument('--used', type=Path, default=E / 'work/practice-4/used.json')
args = parser.parse_args()
file = args.out / 'STARTS.json'
if file.exists():
    parser.error(f'{file} is there already; a list that is handed over never changes')
(bad, hashes), why, rows = forbidden(args.data), Counter(), {'80+': [], '40-79': []}
never = bad | set((E / 'work/displaced/test-piles.txt').read_text().split()) | set((E / 'work/turn-15/skip-further.txt').read_text().split())
used = {tuple(pair) for pair in json.loads(args.used.read_text())}
for name, made in json.loads(args.guess.read_text()).items():
    run = Path(made['saved'])
    pile, doc = run.parent.name, json.loads((run / 'trajectory.json').read_bytes())
    assert doc['correction'].get('use') == USE and doc['success'] and doc['pile_sha256'] not in hashes and pile not in never and not ask_only(pile) and (pile, made['target']) not in used, run
    assert int(doc['command']['target_index']) == made['target'] and doc['command']['phrase'] == 'grasp', run
    trajectory = load_trajectory(run, piles=args.data / 'piles', robots=args.data / 'robot')
    pieces = len(trajectory.parts)
    row = dict(command='grasp', trajectory=f'{pile}/{run.name}', recording_id=doc['recording_id'], pieces=pieces, target=int(made['target']), goal=None, use='training', source='planner start, never taught', task_group=f'grasp {size(pieces)}', number=0,
               recordings='other-commands/rl-starts-1/data', late=dict(phase='close', offset_s=0., occurrence=0), name='-', seed=0)
    row = next((other for other in variants(row, trajectory, why, (), given=False) if other['distance'] == 'rest'), None)
    if row is not None:
        rows[size(pieces)].append({key: value for key, value in row.items() if key not in ('task', 'distance')} | dict(proven=True, guess=made['guess'], proof=str(run)))
middle, chosen, rng = sum(args.between) / 2, [], np.random.default_rng(5)
for where, count in (('80+', args.large), ('40-79', args.count - args.large)):
    chosen += [rows[where][k] for k in rng.permutation(len(rows[where]))[:count]] if args.spread else sorted(rows[where], key=lambda row: abs(row['guess'] - middle))[:count]
assert len(chosen) == args.count, len(chosen)
chosen = [chosen[k] for k in np.random.default_rng(4).permutation(len(chosen))]
for number, row in enumerate(chosen):
    row.update(name=f'{args.name}-{number:03d}_rest', base=f'{args.name}-{number:03d}', seed=args.first_seed + number)
    place = E / row['recordings'] / 'trajectories' / row['trajectory']
    place.parent.mkdir(exist_ok=True)
    if not place.exists():
        place.symlink_to(os.path.relpath(Path(row.pop('proof')).resolve(), place.parent.resolve()))
    row.pop('proof', None)
args.out.mkdir(exist_ok=True)
file.write_text(json.dumps([dict(row, number=number) for number in range(args.tries) for row in chosen], indent=1))
print({where: len(some) for where, some in rows.items()}, 'made;', len(chosen), 'chosen', Counter(row['task_group'] for row in chosen), len({row['trajectory'].split('/')[0] for row in chosen}), 'piles; guess', np.percentile([row['guess'] for row in chosen], [0, 25, 50, 75, 100]).round(2), dict(why))
