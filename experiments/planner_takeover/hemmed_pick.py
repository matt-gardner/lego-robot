"""Random pieces to compare the planner's limits on, chosen before the limits are.

usage: hemmed_pick.py DATA OUT.json --not-piles FILE [FILE ...] [--count 40] [--seed 7]

Random training piles of 40 pieces and more, one random piece each: one that lies where recordings have their targets, whose narrower side is under 40 mm and that has nothing above it.
No planner is asked, so the pieces are as hard as they are. The start is that of new_starts.py.
"""
import argparse
import json
from pathlib import Path

import turn_data  # First: sets thread counts before numpy.
import numpy as np

import new_starts
from guard import guard_piles
from so101 import arm_planner as planner
from so101.other_targets import in_reach
from so101.trajectory_data import load_trajectory


def bare(scene, target):
    """Whether no point of another piece is over the middle of this one's outline and above its middle."""
    cloud, others = scene.clouds[target], scene.others(target)
    low, high = cloud.min(0), cloud.max(0)
    return not (((others[:, :2] > low[:2] + .003) & (others[:, :2] < high[:2] - .003)).all(1) & (others[:, 2] > (low[2] + high[2]) / 2)).any()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--not-piles', type=Path, nargs='+', required=True)
    parser.add_argument('--count', type=int, default=40)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    banned = guard_piles(args.data).union(*(path.read_text().split() for path in args.not_piles))
    rng, arm, chosen, passed = np.random.default_rng(args.seed), new_starts.begin(args.data), [], []
    piles = sorted(path.name for path in (args.data / 'trajectories').glob('pile_*') if path.name not in banned)
    for i in rng.permutation(len(piles)):
        if len(chosen) == args.count:
            break
        pile = piles[i]
        if len(json.loads((args.data / 'piles' / pile / 'pile.json').read_text())['plan']) < 40:
            continue
        try:
            folder, doc = new_starts.recording_of(args.data, pile)
        except ValueError:  # No grasp or place that may be used.
            continue
        _, trial = new_starts.at_start(arm, load_trajectory(folder), doc['command']['target_index'])
        scene = planner.Scene(trial.demo.scene.parts, np.asarray(trial.demo.world.poses(), float), trial.demo.scene.walls)
        good = [k for k in range(len(scene.clouds)) if in_reach(scene.centre(k)) and np.ptp(scene.clouds[k], axis=0)[:2].min() < .04 and bare(scene, k)]
        if not good:
            passed.append(pile)
            continue
        chosen.append(dict(pile=pile, target=int(good[int(rng.integers(len(good)))]), pieces=len(scene.clouds), of=len(good)))
        print(chosen[-1], flush=True)
        args.out.write_text(json.dumps(chosen, indent=1))
    print(len(chosen), 'pieces;', sum(row['pieces'] >= 80 for row in chosen), 'in piles of 80 and more; without such a piece', passed)


if __name__ == '__main__':
    main()
