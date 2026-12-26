"""against_recordings.py in one line a band: share of states where the planner's orders are near the recording's. usage: against_recordings_short.py DATA OUT"""
import json
from pathlib import Path
import sys

import numpy as np

from against_recordings_table import choice, compare
from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder

data, out = Path(sys.argv[1]), Path(sys.argv[2])
demo_recorder.engine(wheels=data / 'engine')
arm = planner.Arm(str(data / 'robot' / ROBOT))
rows = [row for row in (json.loads(path.read_text()) for path in sorted(out.glob('pile_*.json'))) if 'none' not in row]
off = np.array([row['off_rad'] for row in rows])
print('engine off by over 1e-6 rad in', int((off > 1e-6).sum()), ', over .01 in', int((off > .01).sum()), 'of', len(rows))
for words, keep in (('all states', lambda row: True), ('only states that repeat exactly', lambda row: row['off_rad'] <= 1e-6)):
    for answer in ('now', 'told', 'older'):
        for name, bands in (('within 50 mm', (0, 1, 2)), ('0-5', (0,)), ('5-20', (1,)), ('20-50', (2,)), ('50-200 mm', (3, 4)), ('over 200 mm', (5,))):
            some = [row for row in rows if keep(row) and row['band'] in bands and row['answers'][answer]['success']]
            if not some:
                continue
            apart = np.array([compare(arm, kept['recording'], kept[answer]) for row in some for kept in [np.load(out / f"{row['name']}.npz")]])
            place = np.hypot(apart[:, :, 2], apart[:, :, 3])
            half, one = apart[:, 0], apart[:, 1]
            same = np.mean([choice(row['grasp'], row['answers'][answer]['grasp']) == 'same' for row in some])
            later = np.percentile([row['answers'][answer]['closes_s'] - row['closes_s'] for row in some], [10, 50, 90]).round(2)
            print(f"{words}; {answer:5} {name:12} {len(some):3}: same grasp {same:4.0%}; turn within 7 deg after .5 s {np.mean(abs(half[:, 0]) <= 7):4.0%}, 1 s {np.mean(abs(one[:, 0]) <= 7):4.0%}, rms 1 s {np.sqrt((one[:, 0] ** 2).mean()):5.1f}; "
                  f"level within 5 mm {np.mean(half[:, 2] <= 5):4.0%}, {np.mean(one[:, 2] <= 5):4.0%}; height {np.mean(abs(half[:, 3]) <= 5):4.0%}, {np.mean(abs(one[:, 3]) <= 5):4.0%}; place {np.mean(place[:, 0] <= 5):4.0%}, {np.mean(place[:, 1] <= 5):4.0%}; closes later {later}")
