"""turn_gain.py's question to the planner's corrections (the control: did must be need), and what turns they teach. usage: turn_taught.py DATA CORRECTIONS.json OUT.json"""
import json
import math
from pathlib import Path
import sys

import place_error
import numpy as np

from from_rest import Judge
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
from turned_near_piece import closing_way

data = Path(sys.argv[1])
place_error.begin(data)
arm, E, use, frames, rows = place_error.ARM, data.parent, {}, {}, []
wrap = lambda angle: (angle + 90) % 180 - 90
facing = lambda q: math.degrees(closing_way(planner.rotation(arm.site(q)[3:])))
for name in ('dagger-1', 'dagger-1-rest', 'dagger-2', 'dagger-2-held', 'dagger-2-right', 'dagger-2-slow', 'dagger-3'):
    use.update(json.loads((E / 'results' / name / 'use.json').read_text()))
    frames.update(json.loads((E / 'results' / name / 'frames.json').read_text()))
some = [row for row in json.loads(Path(sys.argv[2]).read_text()) if row['recording'] in use]
print(len(some), 'corrections before the lift')
order = np.random.default_rng(0).permutation(len(some))
for n, k in enumerate(order):
    row, look = some[k], frames[some[k]['recording']]
    recording = load_trajectory(Path(use[row['recording']]['folder']), piles=data / 'piles', robots=data / 'robot')
    begin, joints = recording.doc['correction']['decision_tick'], recording['tick_joint_positions_rad'].astype(float)
    close = begin + int(np.flatnonzero(recording['tick_phase'][begin:] == 'close')[0])
    seen = begin if look['seen'] is None or look['seen'] <= look['start'] else int(recording.observation_ticks[look['seen']])
    stayed = joints[close].copy()
    stayed[4] = joints[min(seen, close)][4]
    did = wrap(facing(joints[close]) - facing(stayed))
    out = dict(recording=row['recording'], attempt=row['attempt'], made=row['made'], command=row['command'], seen=look['seen'] is not None, did=did)
    if n < 60:  # The judge is slow; the control needs no more.
        frame = int(np.searchsorted(recording.observation_ticks, close, side='right')) - 1
        at = Judge(recording, recording.command['target_index'])(recording['body_poses_xyz_wxyz'][frame].astype(float), joints[close])
        out['turn'] = at and at['turn']
    rows.append(out)
Path(sys.argv[3]).write_text(json.dumps(rows))
known = [row for row in rows if row.get('turn') is not None]
did, need = np.array([row['did'] for row in known]), np.array([wrap(row['did'] - row['turn']) for row in known])
print(f"control, {len(known)}: off at the closing {np.percentile(np.abs([row['turn'] for row in known]), [50, 90]).round(1)}, slope did on need {(did * need).sum() / (need ** 2).sum():.2f}")
turns = np.abs([row['did'] for row in rows])
print('all: turn after the piece is seen, 25/50/75%', np.percentile(turns, [25, 50, 75]).round(0), {f'{a} to {b}': int(((turns >= a) & (turns < b)).sum()) for a, b in ((0, 5), (5, 15), (15, 30), (30, 60), (60, 91))}, 'never seen', sum(not row['seen'] for row in rows))
