"""Keep only those starts of a list of planner_starts.py from which the recording itself succeeds, played as a policy would.

usage: prove_starts.py DATA STARTS.json PROVEN.json [--processes 5]

A correction may hold more than its command allows a policy: before the planner took over, a policy may have touched
a piece, which ends a view. And after many seconds a push may end elsewhere when 30 targets a second are sent instead of
the recorded 500. So each start is prepared as scripts/serve_episodes.py does it, and the recording's targets are sent
from there. A start with the hand put wrong is proven without the shift, and only prepared with it. DATA is the folder that
planner_starts.py made, OUT/data. Starts that fail are listed in PROVEN.json's neighbour, NAME.refused.json, with the reason.
"""
import argparse
from collections import Counter
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart
from so101.trajectory_data import load_trajectory

LIMIT_S = 600.  # Of physics, as in serve_episodes.py.


def proof(job):
    """``(start, why it is not proven or None)``."""
    data, start = job
    began = time.time()
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = LIMIT_S
        demo_recorder.engine(wheels=data / 'engine')
        arm, recording = planner.Arm(str(data / 'robot' / ROBOT)), load_trajectory(data / 'trajectories' / start['trajectory'])
        build = dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)
        plain = {name: value for name, value in start['late'].items() if name != 'joint_offset'}
        shifted = 'joint_offset' in start['late']
        if not PreparedStart(arm, recording, plain, build=build, allow_achieved=shifted).proven(recording):
            return start, 'the recording does not succeed from here'
        if shifted:
            PreparedStart(arm, recording, start['late'], build=build)
    except Exception as error:
        return start, f'{type(error).__name__}: {error}'
    return dict(start, proof='the recording succeeds from here' + (' without the shift' if shifted else ''), proof_s=round(time.time() - began, 1)), None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('starts', type=Path)
    parser.add_argument('proven', type=Path)
    parser.add_argument('--processes', type=int, default=5)
    parser.add_argument('--evaluation', action='store_true', help='a test on reserved piles, from test_starts.py; without this no reserved pile is taken')
    args = parser.parse_args()
    if args.proven.exists():
        raise SystemExit(f'{args.proven} is there already')
    starts, names = json.loads(args.starts.read_text()), reserved_piles(args.data)[0]
    if bad := [row['trajectory'] for row in starts if (row['trajectory'].split('/')[0] in names) != args.evaluation]:
        raise SystemExit(f"{'not reserved' if args.evaluation else 'reserved'} piles: {bad}")
    log, name = args.proven.with_suffix('.each.jsonl'), lambda start: json.dumps(start, sort_keys=True)  # One line for each start as it is done, so that a run that was stopped goes on where it was.
    done = {}
    for line in log.read_text().splitlines() if log.exists() else ():
        try:
            row = json.loads(line)
        except ValueError:  # Cut off when the run was stopped.
            continue
        done[name(row['asked'])] = row['start'], row['why']
    left = [start for start in starts if name(start) not in done]
    print(len(done), 'done before,', len(left), 'left', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=8) as pool, log.open('a') as file:
        file.write('\n')
        for asked, (start, why) in zip(left, pool.imap(proof, [(args.data, start) for start in left])):
            done[name(asked)] = start, why
            file.write(json.dumps(dict(asked=asked, start=start, why=why)) + '\n')
            file.flush()
    found = [done[name(start)] for start in starts]
    good, bad = [start for start, why in found if why is None], [dict(start, why=why) for start, why in found if why is not None]
    args.proven.with_suffix('.refused.json').write_text(json.dumps(bad, indent=1) + '\n')
    partial = args.proven.with_suffix('.partial')
    partial.write_text(json.dumps(good, indent=1) + '\n')
    partial.rename(args.proven)
    asked, kept = (Counter((row['command'], row['kind']) for row in rows) for rows in (starts, good))
    print({' '.join(key): f'{kept[key]} of {count}' for key, count in sorted(asked.items())})
    print('refused', dict(Counter(row['command'] + ': ' + row['why'].split(' at ')[0][:90] for row in bad)))


if __name__ == '__main__':
    sys.exit(main())
