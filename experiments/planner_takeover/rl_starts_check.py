"""Load every start as the trial server does: the recording must reproduce up to it. usage: rl_starts_check.py STARTS.json OUT.jsonl [--workers N]

OUT gets a line a start: name, ok or the error, whether the hand touches any piece there, and the time it took.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import time

from so101.demo_recorder import engine
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
ARM = None


def check(row):
    global ARM
    began, data = time.monotonic(), E / row['recordings']
    if ARM is None:
        engine(json.loads((data / 'trajectories' / row['trajectory'] / 'trajectory.json').read_bytes())['engine'], data / 'engine')
        from new_starts import begin
        ARM = begin(data)
    from so101.policy_trial import PolicyTrial
    try:
        trajectory = load_trajectory(data / 'trajectories' / row['trajectory'], piles=data / 'piles', robots=data / 'robot')
        assert trajectory.command['target_index'] == row['target'] and trajectory.doc['recording_id'] == row['recording_id'], 'another piece'
        trial = PolicyTrial(ARM, trajectory, late=row['late'])
        return dict(name=row['name'], ok=True, tick=trial.late['tick'], most_lift=float(trial.late['most_lift']), s=round(time.monotonic() - began, 1))
    except Exception as error:
        return dict(name=row['name'], ok=False, error=f'{type(error).__name__}: {error}', s=round(time.monotonic() - began, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('starts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    good, bad, builds = 0, 0, {}
    done = {line['name'] for line in map(json.loads, args.out.read_text().splitlines()) if line['ok']} if args.out.exists() else set()
    for row in json.loads(args.starts.read_text()):
        if row['name'] not in done:
            engine = json.loads((E / row['recordings'] / 'trajectories' / row['trajectory'] / 'trajectory.json').read_bytes())['engine']
            builds.setdefault((engine['native_sha256'], json.dumps(engine['settings'], sort_keys=True)), []).append(row)
    with args.out.open('a') as out:
        for rows in builds.values():  # A process keeps the engine build it began with.
            with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
                for line in pool.map(check, rows):
                    out.write(json.dumps(line) + '\n')
                    out.flush()
                    good, bad = good + line['ok'], bad + (not line['ok'])
                    if not line['ok']:
                        print(line, flush=True)
    print(good, 'reproduce,', bad, 'do not')


if __name__ == '__main__':
    main()
