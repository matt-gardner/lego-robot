"""The same standing hands answered again: the state is made from each recording's own first frame, repeated up to its decision, and asked anew.

usage: stand_again.py DATA FROM_FOLDER OUT [--processes 8] [--use FILE]     FROM_FOLDER, OUT: before-lift folders of stand_mass.py's sets; --use: only these recordings. OUT/looked/ID.json; goes on where it stopped
"""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import time
import traceback
import types

import side_scenes as side  # First: sets thread counts before numpy.
import numpy as np

import elsewhere
import new_starts
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
import stand_mass
import turned_near_piece

turning = side.turning
ASKED = 'made', 'same_state', 'right_grasps'


def study(job):
    args, folder = job
    began, doc = time.process_time(), json.loads((folder / 'trajectory.json').read_text())
    entry, target = doc['correction'], doc['command']['target_index']
    try:
        arm = new_starts.begin(args.data)
        recording = load_trajectory(folder, piles=args.data / 'piles', robots=args.data / 'robot')
        scene = planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][0].astype(float), recording.static_boxes)
        trial = stand_mass.Standing(arm, scene, target, recording['tick_joint_positions_rad'][0].astype(float))
        tick, start = len(trial.demo.recorder.requested), np.asarray(trial.demo.recorder.q[-1], float)
        off = float(np.abs(start - recording['tick_joint_positions_rad'][entry['decision_tick']]).max())
        if tick != entry['decision_tick'] or off > 1e-9:
            raise RuntimeError(f'another state: tick {tick}, {off} rad')
        fits = turned_near_piece.fitting(arm, planner.Scene(trial.demo.scene.parts, np.asarray(trial.demo.world.poses(), float), trial.demo.scene.walls), target, arm.site(start), start)
        turning.fitting, turning.grasp, turning.OFF_LEAST = (lambda *_: fits), stand_mass.one_try, 5.
        mark = entry['side']
        row = turning.answer(args, arm, trial, types.SimpleNamespace(doc=doc), dict(recording=entry['recording'], late=None, what='W', turned=None, side=mark, more=dict({key: entry[key] for key in ASKED if key in entry}, flow='arrived', instead_of=doc['recording_id']),
                                                                                       target=target, weights=elsewhere.MADE_BY), mark['id'], {})
    except Exception as error:
        row = dict(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc())
    (args.out / 'looked' / f"{doc['recording_id']}.json").write_text(json.dumps(row, default=float, indent=1))
    return row['result'], round(time.process_time() - began, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('made', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--use', type=Path)
    parser.add_argument('--processes', type=int, default=8)
    args = parser.parse_args()
    vars(args).update(near=True, three=True, two=False, small=False, alone=False, sinking=True, hands_three=True, evaluation=False, corrections=args.out)
    (args.out / 'looked').mkdir(parents=True, exist_ok=True)
    for name in ('piles', 'robot', '.rust-pile-flat-index.json'):
        if not (args.out / name).is_symlink():
            (args.out / name).symlink_to(Path('../../../data') / name)
    use = set(args.use.read_text().split()) if args.use else None
    todo = [path.parent for path in sorted(args.made.glob('trajectories/*/*/trajectory.json')) if (use is None or json.loads(path.read_text())['recording_id'] in use)]
    todo = [folder for folder in todo if not (args.out / 'looked' / f"{json.loads((folder / 'trajectory.json').read_text())['recording_id']}.json").exists()]
    words, spent = Counter(), 0
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=8) as pool:
        for result, seconds in pool.imap_unordered(study, [(args, folder) for folder in todo], chunksize=1):
            words[result[:70]] += 1
            spent += seconds
    print(len(todo), 'asked again;', dict(words), round(spent), 's')


if __name__ == '__main__':
    main()
