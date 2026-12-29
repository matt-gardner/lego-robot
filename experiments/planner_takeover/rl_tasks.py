"""Tasks for reinforcement learning from ordinary recordings, each at several distances from the closing. usage: rl_tasks.py DATA OUT.json --not STARTS.json ... --first-seed N [--count N] [--seed 1] [--name task]

A task is a piece of a pile with the recording of its grasp, or of a place (starts before its grasp). Its rows are rows of STARTS.json (see rl_distances.py: ``task``, ``distance`` '1.5', '2.5', '3.5' or 'rest', ``before_s``), one for each distance that the recording has; whoever trains takes one of them.
``group`` is the command and the size of the pile, such as 'grasp 40-79'. No forbidden pile, none that is only asked, no pile and piece of the lists after --not, and no pile and piece twice.
Order: the three sizes in turns as long as they last, two grasps to one place, a pile's second task only when every pile of its group has had its first.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from rl_distances import variants
from rl_starts import ask_only, forbidden
from so101.trajectory_data import load_trajectory

SIZES = ('80+', '40-79', '<40')


def size(pieces):
    return '<40' if pieces < 40 else '40-79' if pieces < 80 else '80+'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--not', type=Path, nargs='+', required=True, dest='without')
    parser.add_argument('--first-seed', type=int, required=True)
    parser.add_argument('--count', type=int, default=10 ** 6)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--name', default='task')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'{args.out} is there already; a list that is handed over never changes')
    rng, (bad, hashes), data = np.random.default_rng(args.seed), forbidden(args.data), args.data
    taken = {(row['trajectory'].split('/')[0], row['target']) for path in args.without for row in json.loads(path.read_text())}
    queues, turns = defaultdict(list), Counter()
    folders = [path for path in sorted((data / 'trajectories').glob('pile_*')) if path.name not in bad and not ask_only(path.name)]
    for folder in (folders[k] for k in rng.permutation(len(folders))):
        paths, pieces = sorted(folder.glob('traj_*/trajectory.json')), None
        for path in (paths[k] for k in rng.permutation(len(paths))):
            doc = json.loads(path.read_bytes())
            command, target = doc['command']['phrase'], int(doc['command']['target_index'])
            if command not in ('grasp', 'place') or not doc['success'] or doc['sft_exclusion'] or 'engine' not in doc or doc['pile_sha256'] in hashes:
                continue
            pieces = pieces or len(json.loads((data / 'piles' / folder.name / 'pile.json').read_text())['plan'])
            group = command, size(pieces)
            queues[group].append((turns[folder.name, group], len(queues[group]), path.parent, doc['recording_id'], target, doc['command'].get('goal_xy'), pieces))
            turns[folder.name, group] += 1
    for some in queues.values():
        some.sort(key=lambda entry: entry[:2])
    rows, tasks, why, k, empty = [], [], Counter(), 0, set()
    while len(tasks) < args.count and len(empty) < len(SIZES):
        where, command = SIZES[k % 3], 'place' if k // 3 % 3 == 2 else 'grasp'
        k += 1
        while True:
            queue = queues[command, where] or queues['grasp' if command == 'place' else 'place', where]
            if not queue:
                empty.add(where)
                break
            _, _, folder, name, target, goal, pieces = queue.pop(0)
            if (folder.parent.name, target) in taken:
                continue
            trajectory = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot')
            if not (trajectory['tick_phase'] == 'close').any():
                why['all', 'no closing'] += 1
                continue
            kind = trajectory.doc['command']['phrase']
            row = dict(command=kind, trajectory=f'{folder.parent.name}/{folder.name}', recording_id=name, pieces=pieces, target=target, goal=trajectory.command.get('goal_xy'), use='training', source='recording', group=f'{kind} {where}', recordings='data', number=0,
                       seed=args.first_seed + len(tasks), name=f'{args.name}-{len(tasks):04d}', late=dict(phase='close', offset_s=0., occurrence=0))
            found = list(variants(row, trajectory, why, (1.5, 2.5, 3.5), given=False))
            if not found:
                continue
            taken.add((folder.parent.name, target))
            tasks.append(row)
            rows += found
            break
    args.out.write_text(json.dumps(rows, indent=1))
    print(len(tasks), 'tasks,', len(rows), 'rows,', len({row['trajectory'].split('/')[0] for row in tasks}), 'piles')
    for group in sorted({row['group'] for row in tasks}):
        some = [row for row in rows if row['group'] == group]
        print(f"  {group:12} {sum(row['group'] == group for row in tasks):4} tasks", dict(Counter(row['distance'] for row in some)), 'rest is s before closing', np.percentile([row['before_s'] for row in some if row['distance'] == 'rest'], [0, 50, 100]).round(1).tolist())
    for n in (100, 300, 600, 1000):
        print(f'  first {n}:', dict(Counter(size(row['pieces']) for row in tasks[:n])), dict(Counter(row['command'] for row in tasks[:n])), len({row['trajectory'].split('/')[0] for row in tasks[:n]}), 'piles')
    print({f'{a}: {b}': n for (a, b), n in sorted(why.items()) if b != 'made'})


if __name__ == '__main__':
    main()
