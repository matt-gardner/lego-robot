"""Moments to try aim_test.py with, until the audited list comes: the last plan before the jaws first shut in grasps of dagger-8. usage: aim_moments_try.py COUNT OUT.json"""
import json
import os
from pathlib import Path
import sys

import numpy as np

folder, out = Path(os.environ['LEGO_PLANNER']) / 'other-commands/dagger-8/attempts', []
for r in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()):
    if r['command'] == 'grasp' and r['pieces'] >= 40 and len(out) < int(sys.argv[1]):
        with np.load(folder / 'decisions' / f"{r['attempt']}.npz") as z:
            shut = np.flatnonzero(z['applied_before_rad'][:, 5] < -.1)
            if len(shut) and shut[0] > 1:
                out.append(dict(round='dagger-8', name=r['attempt'], tick=int(round(z['time_s'][shut[0] - 1] / .002)), aim='right' if r['success'] else 'wrong', nearest_piece=None))
Path(sys.argv[2]).write_text(json.dumps(out))
print(len(out))
