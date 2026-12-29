"""The same starts for reinforcement learning at other distances from the closing. usage: rl_distances.py DATA OUT.json STARTS.json [STARTS-2.json ...] [--first NAME ...]

Of every start (a task: pile, recording, piece) rows at 1.5, 4 and 6 s before the jaws close and from rest, as rows of STARTS.json with ``task`` (the start's name), ``distance`` ('1.5', 'given', '4', '6' or 'rest'), ``before_s`` and the name TASK@DISTANCE; 'given' is the start itself, unchanged but for its name.
From rest is where every attempt begins: phase approach, 0.034 s after it sets out. Recordings close about 4.6 s after that, so 6 s exists in long ones only (corrections, whose first part is the policy's own).
Left out: where the recording does not reach back so far (at least 0.3 s after setting out), the jaws are not open, or the told piece does not lie as at the beginning. Tasks in the order given: those of --first, then grasps, then places.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from rl_starts import REST, forbidden
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.policy_trial import start_tick
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
DISTANCES, REST_LATE = (1.5, 4., 6.), dict(phase='approach', offset_s=.034, occurrence=0)


def variants(row, trajectory, why, distances=DISTANCES, given=True):
    phases, told, target = trajectory['tick_phase'], trajectory['requested_joint_targets_rad'][:, 5], row['target']
    closes = int((np.flatnonzero((phases[1:] == 'close') & (phases[:-1] != 'close')) + 1)[row['late']['occurrence']])
    rest, poses = start_tick(trajectory, **REST_LATE), trajectory['body_poses_xyz_wxyz'][:, target].astype(float)
    first = int(np.searchsorted(trajectory['time_s'], .5))
    wanted = [(f'{before:g}', dict(row['late'], offset_s=-before)) for before in distances] + [('rest', REST_LATE)]
    if given:
        wanted.insert(1, ('given', row['late']))
    for distance, late in wanted:
        if distance not in ('given', 'rest') and closes + late['offset_s'] / DT < rest + .3 / DT:
            why[distance, 'the recording begins later'] += 1
            continue
        tick = start_tick(trajectory, **late)
        now = int(np.searchsorted(trajectory.observation_ticks, tick, side='right')) - 1
        if told[tick - 1] < grasping.SHUT + .07:
            why[distance, 'jaws shut'] += 1
        elif np.abs(poses[now, :3] - poses[first, :3]).max() > REST:
            why[distance, 'piece moved'] += 1
        else:
            why[distance, 'made'] += 1
            kind = 'whole' if distance == 'rest' else 'late'
            yield dict(row, name=f"{row['name']}@{distance}", task=row['name'], distance=distance, before_s=round((closes - tick) * DT, 2), late=late, kind=kind, test_kind=kind, open_rad=round(float(told[tick - 1]), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('starts', type=Path, nargs='+')
    parser.add_argument('--first', nargs='*', default=[])
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'{args.out} is there already; a list that is handed over never changes')
    tasks, why, rows, (bad, _) = [row for path in args.starts for row in json.loads(path.read_text())], Counter(), [], forbidden(args.data)
    assert set(args.first) <= {row['name'] for row in tasks}
    tasks.sort(key=lambda row: (row['name'] not in args.first, args.first.index(row['name']) if row['name'] in args.first else 0, row['command'] != 'grasp'))
    for row in tasks:
        assert row['trajectory'].split('/')[0] not in bad, row['trajectory']
        rows += variants(row, load_trajectory(E / row['recordings'] / 'trajectories' / row['trajectory'], piles=args.data / 'piles', robots=args.data / 'robot'), why)
    assert len({row['name'] for row in rows}) == len(rows)
    args.out.write_text(json.dumps(rows, indent=1))
    print(len(tasks), 'tasks,', len(rows), 'rows')
    for some, name in (([row for row in rows if row['task'] in args.first], 'first'), ([row for row in rows if row['command'] == 'grasp'], 'grasps'), ([row for row in rows if row['command'] == 'place'], 'places')):
        print(f'{name}: {len({row["task"] for row in some})} tasks', {d: sum(row['distance'] == d for row in some) for d in ('1.5', 'given', '4', '6', 'rest')}, 'from rest, s before closing', np.percentile([row['before_s'] for row in some if row['distance'] == 'rest'] or [0], [0, 50, 90, 100]).round(1).tolist())
    print({f'{a}: {b}': n for (a, b), n in sorted(why.items()) if b != 'made'})
    print('sets of distances:', Counter(' '.join(row['distance'] for row in rows if row['task'] == task['name']) for task in tasks))


if __name__ == '__main__':
    main()
