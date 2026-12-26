"""Which links of the hand press on the piece, by replay, in states of miss_states.py whose jaws are shut. usage: pressed_after_miss.py DATA OUT_OF_MISS_STATES RESULT.json [PROCESSES]"""
from collections import Counter
import json
import math
import multiprocessing
from pathlib import Path
import sys
import traceback

from planner_takeover import PATIENT_S, advance  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])


def look(folder):
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=DATA / 'engine')
        arm, doc = planner.Arm(str(DATA / 'robot' / ROBOT)), json.loads((folder / 'trajectory.json').read_text())
        correction = doc['correction']
        start = PreparedStart(arm, load_trajectory(DATA / 'trajectories' / correction['recording']), correction['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
        with np.load(folder / 'motion.npz', allow_pickle=False) as file:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        trial = Slot().begin(start)
        off = advance(trial, motion, correction['decision_tick'])
        recorder = trial.demo.recorder
        return dict(id=folder.name, state=correction['closing']['state'], twin=correction['closing']['twin'], off=off, press=sorted(map(str, recorder.carriers()[0])), touches=bool(trial.demo.target in continuation.arm_touches(recorder.world)),
                    fingers=len(set(planner.FINGERS) & set(recorder.carriers()[0])), jaw_deg=math.degrees(recorder.q[-1][5]))
    except Exception:
        return dict(id=folder.name, error=traceback.format_exc()[-300:])


if __name__ == '__main__':
    folders = [path.parent for path in sorted((OUT / 'all/trajectories').glob('*/*/trajectory.json')) if json.loads(path.read_text())['correction']['closing']['state'] in ('shut beside', 'holds')]
    with multiprocessing.get_context('spawn').Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 3, maxtasksperchild=20) as pool:
        rows = pool.map(look, folders, chunksize=2)
    Path(sys.argv[3]).write_text(json.dumps(rows, default=float))
    print(len(rows), 'states;', sum('error' in row for row in rows), 'errors;', Counter((row['state'], row['fingers'], row['touches']) for row in rows if 'error' not in row), '; off at most', max(row['off'] for row in rows if 'error' not in row))
    for state in ('shut beside', 'holds'):
        print(state, 'jaw angle 5/25/50/75/95%', np.percentile([row['jaw_deg'] for row in rows if row.get('state') == state], [5, 25, 50, 75, 95]).round(1))
