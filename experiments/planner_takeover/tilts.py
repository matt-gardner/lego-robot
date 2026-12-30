"""How far the hand leans from upright where it closes, for every recording with a closing. usage: tilts.py OUT.jsonl DATA FOLDER ... [--processes 3]

tilt_deg  angle between the hand's long axis (z of the arm's ``grasp`` site, along the fingers) and the vertical, from the joints really reached at the first tick of the recording's
          last ``close`` phase (in a correction: after its decision); 0 is straight down
A FOLDER is searched for trajectory.json. One line per recording_id and recording_sha256: id, sha256, folder, pile, target, command, pieces, tilt_deg, lean_deg (signed: positive leans the fingers
towards the base, from the arm's bending axis), start_tilt_deg (at a correction's decision or the first tick) and closings. Goes on where it stopped; nothing in the folders is changed.
"""
import argparse
from collections import Counter
import json
import multiprocessing
import os
from pathlib import Path
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder

ARM = None


def tilt(arm, joints):
    """``(tilt, lean)`` in degrees of the hand at these joints."""
    up = planner.rotation(arm.site(joints)[3:])[:, 2]
    up = up if up[2] >= 0 else -up
    bend = arm.bend(joints)
    return float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))), float(np.degrees(np.arctan2(np.dot(np.cross([0., 0., 1.], up), bend), up[2])))


def begin(data):
    global ARM
    demo_recorder.engine(wheels=Path(data) / 'engine')
    ARM = planner.Arm(str(Path(data) / 'robot' / ROBOT))


def one(folder):
    try:
        doc = json.loads((Path(folder) / 'trajectory.json').read_text())
        row = dict(id=doc['recording_id'], sha256=doc.get('recording_sha256'), folder=folder, pile=doc['pile_id'], target=doc['command'].get('target_index'), command=doc['command'].get('phrase'),
                   success=doc.get('success'), source=doc.get('source'), correction=bool(doc.get('correction')))
        with np.load(Path(folder) / 'motion.npz') as motion:
            joints, phases = motion['tick_joint_positions_rad'].astype(float), motion['tick_phase'].astype(str)
        first = (doc.get('correction') or {}).get('decision_tick') or 0
        closing = phases[first:] == 'close'
        starts = first + np.flatnonzero(closing & ~np.r_[False, closing[:-1]])
        row['closings'] = len(starts)
        if len(starts):
            row['tilt_deg'], row['lean_deg'] = (round(value, 2) for value in tilt(ARM, joints[starts[-1]]))
            row['start_tilt_deg'] = round(tilt(ARM, joints[min(first, len(joints) - 1)])[0], 2)
        return row
    except Exception:
        return dict(folder=folder, error=traceback.format_exc()[-300:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=3)
    args = parser.parse_args()
    done = {json.loads(line)['folder'] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    todo = [path for folder in args.folders for path, _, files in os.walk(folder, followlinks=True) if 'trajectory.json' in files and path not in done]
    print(len(todo), 'to do,', len(done), 'done', flush=True)
    counts = Counter()
    with args.out.open('a') as out, multiprocessing.get_context('spawn').Pool(args.processes, begin, (args.data,)) as pool:
        for row in pool.imap_unordered(one, todo, chunksize=20):
            out.write(json.dumps(row) + '\n')
            counts['error' if 'error' in row else 'no closing' if not row['closings'] else 'closing'] += 1
    print(dict(counts))


if __name__ == '__main__':
    main()
