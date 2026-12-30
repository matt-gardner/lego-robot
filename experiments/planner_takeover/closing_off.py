"""How far the closing roll of each recording is from the nearest grasp that fits. usage: closing_off.py DATA OUT.jsonl SET/trajectories ... (3 processes)"""
import json
import multiprocessing
from pathlib import Path
import sys

import next_set_audit as audit  # First: sets thread counts before numpy.
import numpy as np
import place_error


def one(folder):
    try:
        recording = audit.load_trajectory(Path(folder), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
        begin, phases, target = recording.doc['correction']['decision_tick'], recording['tick_phase'], recording.command['target_index']
        close = begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
        way = audit.manners(recording, begin, close, audit.Judge(recording, target), len(phases) - 1)
        roll = np.degrees(recording['tick_joint_positions_rad'][[begin, close], 4].astype(float))
        return dict(id=recording.doc['recording_id'], set=Path(folder).parts[-4], off_turn=way['off_turn'], off_level=way['off_level'], roll_done=float(roll[1] - roll[0]), closes_s=way['closes_s'])
    except Exception as error:
        return dict(folder=folder, error=str(error)[:200])


if __name__ == '__main__':
    jobs = [str(path.parent) for name in sys.argv[3:] for path in sorted(Path(name).glob('*/*/trajectory.json'))]
    with multiprocessing.get_context('spawn').Pool(4, place_error.begin, (Path(sys.argv[1]),)) as pool, open(sys.argv[2], 'w') as out:
        for row in pool.imap_unordered(one, jobs):
            out.write(json.dumps(row, default=float) + '\n')
            out.flush()
