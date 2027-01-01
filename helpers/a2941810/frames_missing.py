"""Frames of seeing for grasps of a built set that no frames.json names, only where the set they come from has the same convention in all its others: the hand stands at the piece, so it is seen from the decision on (seen = start = decision). usage: frames_missing.py round-rlN SET   -> frames-missing-N.json"""
import json
import os
from pathlib import Path
import sys

import numpy as np

W, P, D = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT']) / 'data/corrections' / sys.argv[1]
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.trajectory_data import load_trajectory

store = D / 'sft'
report = json.loads((store / 'revisions' / json.loads((store / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
known = set(json.loads((W / 'blind-of-g/corrections.json').read_text()))
for f in P.glob('results/*/frames.json'):
    known |= json.loads(f.read_text()).keys()
own, entries = json.loads((P / 'results' / sys.argv[2] / 'frames.json').read_text()), report['corrections']
alike = [row['seen'] == row['start'] == entries[rid]['decision_frame'] for rid, row in own.items() if rid in entries]
print('others of', sys.argv[2], len(alike), 'seen = start = decision in', sum(alike))
assert alike and all(alike), 'another convention there'
found = {}
for rid, row in report['recordings'].items():
    if row['command'] == 'grasp' and rid not in known:
        assert (D / 'trajectories' / row['trajectory']).resolve().parts[-5] == sys.argv[2], row['trajectory']
        t, frame = load_trajectory(D / 'trajectories' / row['trajectory']), entries[rid]['decision_frame']
        ticks = np.asarray(t.observation_ticks)
        asked = np.asarray(t['requested_joint_targets_rad'])[np.minimum(ticks, len(t['requested_joint_targets_rad']) - 1), 5]
        shut = np.flatnonzero(asked[frame:] < -.1)
        found[rid] = dict(seen=frame, start=frame, closes=int(frame + shut[0]), done150=0.)
(W / f"frames-missing-{sys.argv[1].removeprefix('round-rl')}.json").write_text(json.dumps(found))
print(found)
