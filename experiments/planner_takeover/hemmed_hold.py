"""Whether the piece stays in the hand for two seconds more: replays a correction from its start and holds on. usage: hemmed_hold.py RECORDING_FOLDER ...     code of the recordings' own engine

``off_mm``: how far the told piece ends from where the recording has it; only an exact replay (0) says anything.
"""
import json
from pathlib import Path
import sys
import types

import turn_data  # First: sets thread counts before numpy.
import numpy as np

from hemmed_try import held_longer
import new_starts
from so101 import demo_recorder
from so101.demo_recorder import ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory

DATA = Path('/mnt/data/lego-planner-takeover/data')


def main():
    arm = new_starts.begin(DATA)
    demo_recorder.ATTEMPT_LIMIT = demo_recorder.SETTLE_LIMIT = 3000.
    for folder in map(Path, sys.argv[1:]):
        recording = load_trajectory(folder, piles=DATA / 'piles', robots=DATA / 'robot')
        orders = recording['requested_joint_targets_rad'].astype(float)
        try:
            trial = Slot().begin(PreparedStart(arm, recording, new_starts.LATE, build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False))
            for order in orders[len(trial.demo.recorder.requested):]:
                trial._tick(order)
            off = np.linalg.norm(np.asarray(trial.demo.pose, float)[:3] - recording['body_poses_xyz_wxyz'][-1][recording.command['target_index']][:3]) * 1e3
            found = held_longer(types.SimpleNamespace(demo=trial.demo, recorder=trial.demo.recorder, arm=arm))
        except Exception as error:
            off, found = np.nan, dict(error=f'{type(error).__name__}: {error}'[:200])
        print(json.dumps(dict(id=recording.doc['recording_id'], off_mm=round(float(off), 3), **found)), flush=True)


if __name__ == '__main__':
    main()
