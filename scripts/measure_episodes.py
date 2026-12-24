"""Episodes per hour and memory per prepared start. usage: measure_episodes.py DATA OUT [--each 6] [--fewest 15] [--most 39] [--seed 0]

Uses training recordings of the current engine build. From each start it plays the recording's own targets, which
succeed and end early, and then holds still, which usually runs into the time limit: a policy lies in between.
Nothing is added to the dataset.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from collect_trajectories import reserved_piles
from so101 import arm_planner as planner
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256, engine
from so101.episodes import PreparedStart, Slot
from so101.policy_trial import RecordedPlayer
from so101.trajectory_data import load_trajectory

LATE = dict(view=dict(phase='view', offset_s=-2.), grasp=dict(phase='close'), place=dict(phase='place'), push=dict(phase='push', occurrence=-1))


def resident():
    return int(Path('/proc/self/statm').read_text().split()[1]) * 4096


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--each', type=int, default=6)
    parser.add_argument('--commands', nargs='+', choices=list(LATE), default=list(LATE))
    parser.add_argument('--fewest', type=int, default=15)
    parser.add_argument('--most', type=int, default=39)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--engine', default=ENGINE_SHA256, help='start of the checksum of the build that made the recordings; the episodes always run in the current one')
    parser.add_argument('--like', type=Path, nargs='+', help='use the recordings of these earlier outputs instead of choosing')
    args = parser.parse_args()
    held = reserved_piles(args.data)[0]
    engine(wheels=args.data / 'engine')
    paths, arm, slot, kept, count = sorted((args.data / 'trajectories').glob('pile_*/traj_*')), None, Slot(), [], defaultdict(int)
    random.Random(args.seed).shuffle(paths)
    if args.like:
        rows = [json.loads(line) for path in args.like for line in path.read_text().splitlines()]
        paths = [args.data / 'trajectories' / name for name in dict.fromkeys(row['recording'] for row in rows if 'refused' not in row)]
    for path in paths:
        if path.parent.name in held or min(count[name] for name in args.commands) >= args.each:
            continue
        doc = json.loads((path / 'trajectory.json').read_text())
        command = doc['command']['phrase']
        if command not in args.commands or not (doc.get('engine') or {}).get('native_sha256', '').startswith(args.engine or '-') or not doc['success'] or doc['sft_exclusion'] or count[command] >= args.each:
            continue
        saved = load_trajectory(path)
        pieces = len(saved.pile.part_bytes)
        if not args.fewest <= pieces <= args.most:
            continue
        arm = arm or planner.Arm(str(args.data / 'robot' / f"robot-{doc['robot_sha256']}.json"))
        before, began = resident(), time.perf_counter()
        row = dict(recording=f'{path.parent.name}/{path.name}', command=command, pieces=pieces, late=LATE[command])
        try:
            start = PreparedStart(arm, saved, LATE[command], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
        except ValueError as error:
            row.update(refused=str(error))
            count[command, 'refused'] += 1
        else:
            count[command] += 1
            kept.append(start)  # Kept, so that the memory of many starts shows.
            row.update(prepare_s=time.perf_counter() - began, state_mb=len(start.state) / 1e6, resident_mb=(resident() - before) / 1e6, remaining_s=start.late['remaining_s'])
            for kind in ('recorded', 'still'):
                began = time.perf_counter()
                trial = slot.begin(start)
                reset, player, still, going = time.perf_counter() - began, RecordedPlayer(saved), None, True
                while going:
                    seen = trial.observe()
                    player.observe(**seen)
                    still = seen['previous_applied'][-1] if still is None else still
                    going = trial.run(player.targets()[:16] if kind == 'recorded' else np.tile(still, (16, 1)))
                stepped = trial.demo.recorder.spent
                result = trial.outcome()
                row[kind] = dict(success=result['success'], failure=result['failure'], reset_ms=reset * 1e3, seconds=time.perf_counter() - began, physics_s=stepped,
                                 simulated_s=result['progress']['simulated_s'] - start.late['tick'] * DT)
        with args.out.open('a') as file:
            file.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    sys.exit(main())
