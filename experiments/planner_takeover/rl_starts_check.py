"""Load every start in today's engine build, as the trials do, and say what state it is. usage: rl_starts_check.py STARTS.json OUT.jsonl [--workers N]

A recording of this build must reproduce exactly. Older builds lead to a similar state only: ``piece_mm`` and ``hand_mm`` say how far the told piece and the hand are from the recorded ones.
A start is ok if it loads, the hand touches nothing there, and the told piece is within 2 mm. OUT gets a line a start, ``s`` is the time it took; goes on where it stopped.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

from so101 import grasp_continuation as grasping
from so101.demo_recorder import ENGINE_SETTINGS, ENGINE_SHA256
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
ARM, NEAR_MM = None, 2.


def check(row):
    global ARM
    began, data = time.monotonic(), E / row['recordings']
    if ARM is None:
        from new_starts import begin
        ARM = begin(data)
    from so101.policy_trial import PolicyTrial
    try:
        trajectory = load_trajectory(data / 'trajectories' / row['trajectory'], piles=data / 'piles', robots=data / 'robot')
        assert trajectory.command['target_index'] == row['target'] and trajectory.doc['recording_id'] == row['recording_id'], 'another piece'
        trial = PolicyTrial(ARM, trajectory, late=row['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
        tick, recorder = trial.late['tick'], trial.demo.recorder
        frame = int(np.searchsorted(trajectory.observation_ticks, tick, side='right')) - 1
        piece = float(np.linalg.norm(np.asarray(recorder.observations[frame][4], float)[row['target'], :3] - trajectory['body_poses_xyz_wxyz'][frame][row['target'], :3])) * 1e3
        hand = float(np.linalg.norm(ARM.site(np.asarray(recorder.q[-1], float))[:3] - ARM.site(trajectory['tick_joint_positions_rad'][tick].astype(float))[:3])) * 1e3
        touches = grasping.arm_touches(trial.demo.world)
        return dict(name=row['name'], ok=not touches and piece <= NEAR_MM, own_build=trial.own_build, tick=tick, touches=touches, piece_mm=round(piece, 2), hand_mm=round(hand, 2), s=round(time.monotonic() - began, 1))
    except Exception as error:
        return dict(name=row['name'], ok=False, error=f'{type(error).__name__}: {error}', s=round(time.monotonic() - began, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('starts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    done = {line['name'] for line in map(json.loads, args.out.read_text().splitlines())} if args.out.exists() else set()
    good = bad = 0
    with args.out.open('a') as out, ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        for line in pool.map(check, [row for row in json.loads(args.starts.read_text()) if row['name'] not in done]):
            out.write(json.dumps(line) + '\n')
            out.flush()
            good, bad = good + line['ok'], bad + (not line['ok'])
            if not line['ok']:
                print(line, flush=True)
    print(good, 'ok,', bad, 'not')


if __name__ == '__main__':
    main()
