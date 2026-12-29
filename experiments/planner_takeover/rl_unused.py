"""Practice tasks on unused piles for the reinforcement learning run: one row for every start-only run that new_starts.py --fresh has made. usage: rl_unused.py DATA RUNS STARTS_DIR FILE --not STARTS.json ... --first-seed N --first-number N

Rows as rl_tasks_one.py writes them (2.5 s before the closing), ``source`` 'unused pile'. The runs are linked into STARTS_DIR/data. Stops if a run is not marked as never taught, or its pile is forbidden or has an ordinary recording.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from new_starts import USE
from rl_distances import variants
from rl_starts import ask_only, forbidden
from rl_tasks import size
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('data', type=Path)
parser.add_argument('runs', type=Path)
parser.add_argument('folder', type=Path)
parser.add_argument('file')
parser.add_argument('--not', type=Path, nargs='+', required=True, dest='without')
parser.add_argument('--first-seed', type=int, required=True)
parser.add_argument('--first-number', type=int, default=0)
args = parser.parse_args()
out, (bad, hashes), rows, why = args.folder / args.file, forbidden(args.data), [], Counter()
if out.exists():
    parser.error(f'{out} is there already; a list that is handed over never changes')
taken = {(row['trajectory'].split('/')[0], row['target']) for path in args.without for row in json.loads(path.read_text())}
for state in sorted((args.runs / 'states').glob('*.json')):
    found = json.loads(state.read_text())
    saved = [row for row in found['rows'] if row.get('saved')]
    why['piles with a task' if saved else 'piles without a task: ' + '; '.join(sorted({row['result'] for row in found['rows']}))] += 1
    for made in saved:
        run = Path(made['saved'])
        pile, doc = run.parent.name, json.loads((run / 'trajectory.json').read_bytes())
        if (pile, made['target']) in taken:
            continue
        if ask_only(pile):  # Practising there would teach.
            why['left out: ask-only pile'] += 1
            continue
        assert doc['correction'] == dict(use=USE) and pile not in bad and doc['pile_sha256'] not in hashes and doc['success'], run
        assert not any((args.data / 'trajectories' / pile).glob('traj_*')), f'{pile} has ordinary recordings'
        trajectory = load_trajectory(run, piles=args.data / 'piles', robots=args.data / 'robot')
        pieces = len(trajectory.parts)
        row = dict(command='grasp', trajectory=f'{pile}/{run.name}', recording_id=doc['recording_id'], pieces=pieces, target=int(made['target']), goal=None, use='training', source='unused pile', task_group=f'grasp {size(pieces)}', number=0,
                   recordings=str((args.folder / 'data').resolve().relative_to(E)), late=dict(phase='close', offset_s=0., occurrence=0), name=f'unused-{args.first_number + len(rows):04d}', seed=args.first_seed + len(rows))
        row = next((other for other in variants(row, trajectory, why, (2.5,), given=False) if other['distance'] == '2.5'), None)
        if row is None:
            continue
        place = args.folder / 'data/trajectories' / row['trajectory']
        place.parent.mkdir(exist_ok=True)
        if not place.is_symlink():
            place.symlink_to(os.path.relpath(run.resolve(), place.parent.resolve()))
        rows.append({key: value for key, value in row.items() if key not in ('task', 'distance')} | dict(name=row['task']))
out.write_text(json.dumps(rows, indent=1))
print(len(rows), 'tasks', Counter(row['task_group'] for row in rows), dict(why))
