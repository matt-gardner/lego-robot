"""How many episode processes this machine carries. usage: measure_scaling.py DATA RECORDINGS.json READY GO [--processes 8 16 24] [--seconds 40]

RECORDINGS.json lists [recording, late start] pairs. All processes prepare their starts first, which creates READY;
the timed part begins when GO exists, so other work needs to pause only for that. Each round lets 1, 8, ... of the
processes play recorded targets for a while and counts simulated seconds.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256


def private():
    """Bytes of this process that it shares with no other."""
    return sum(int(line.split()[1]) * 1024 for line in Path('/proc/self/smaps_rollup').read_text().splitlines() if line.startswith('Private'))


def work(number, data, items, rounds, seconds, barrier, results, arm):
    from so101.episodes import PreparedStart, Slot
    from so101.policy_trial import RecordedPlayer
    from so101.trajectory_data import load_trajectory

    starts, slot = [], Slot()
    for name, late in items[number % len(items):] + items[:number % len(items)]:
        saved = load_trajectory(data / 'trajectories' / name)
        starts.append((PreparedStart(arm, saved, late, build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), saved))
    resident = private() / 1e6
    barrier.wait()
    for active in rounds:
        barrier.wait()
        if number >= active:
            continue
        began, ticks, episodes, k = time.perf_counter(), 0, 0, 0
        while time.perf_counter() - began < seconds:
            start, saved = starts[k % len(starts)]
            trial, player, going, k = slot.begin(start), RecordedPlayer(saved), True, k + 1
            while going and time.perf_counter() - began < seconds:
                player.observe(**trial.observe())
                going = trial.run(player.targets()[:16])
            ticks += len(trial.demo.recorder.requested) - start.late['tick']
            episodes += not going
        results.put((active, number, ticks * DT / (time.perf_counter() - began), episodes, resident))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('recordings', type=Path)
    parser.add_argument('ready', type=Path)
    parser.add_argument('go', type=Path)
    parser.add_argument('--processes', type=int, nargs='+', default=[1, 8, 16, 24])
    parser.add_argument('--seconds', type=float, default=40.)
    args = parser.parse_args()
    # Forks share the libraries and the robot, which take most of a process's memory.
    from so101 import arm_planner as planner
    from so101.demo_recorder import engine
    from so101.trajectory_data import load_trajectory

    context, items = multiprocessing.get_context('fork'), json.loads(args.recordings.read_text())
    first = load_trajectory(args.data / 'trajectories' / items[0][0])
    engine(wheels=args.data / 'engine')
    arm = planner.Arm(str(args.data / 'robot' / f"robot-{first.doc['robot_sha256']}.json"))
    arm.reaches([np.r_[arm.home[:5], arm.opened]])  # Whatever the engine sets up on first use.
    most = max(args.processes)
    barrier, results = context.Barrier(most + 1), context.Queue()
    workers = [context.Process(target=work, args=(i, args.data, items, args.processes, args.seconds, barrier, results, arm)) for i in range(most)]
    for worker in workers:
        worker.start()
    barrier.wait(1800)
    args.ready.touch()
    while not args.go.exists():
        time.sleep(.2)
    for active in args.processes:
        barrier.wait(600)
        rows = [results.get(timeout=600) for _ in range(active)]
        speed = np.array([row[2] for row in rows])
        print(f'{active} processes: {speed.mean():.3f} simulated seconds per second each (slowest {speed.min():.3f}), {speed.sum():.2f} in total, '
              f'{sum(row[3] for row in rows)} episodes finished, {np.mean([row[4] for row in rows]):.0f} MB of its own each', flush=True)
    for worker in workers:
        worker.join()


if __name__ == '__main__':
    sys.exit(main())
