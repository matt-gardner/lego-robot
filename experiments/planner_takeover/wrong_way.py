"""Answers that first turn the hand the wrong way, as a list to leave out of a training. usage: wrong_way.py DATA SETS OUT.json NAME ...

Wrong way: the answer turns the jaws by more than 15 degrees until they close, but after 0.5 s has turned over 5% of that, and at least 2 degrees, against it. A policy carries out
just that first half second. Of a state with several pieces all are listed if one goes the wrong way, as a group is only ever left out as a whole.
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from turned_near_piece import closing_way

data, sets, out = map(Path, sys.argv[1:4])
demo_recorder.engine(wheels=data / 'engine')
arm = planner.Arm(str(data / 'robot' / ROBOT))
signed = lambda a, b: (b - a + math.pi / 2) % math.pi - math.pi / 2
leave, itself = {}, {}
for name in sys.argv[4:]:
    wrong, group_of, members, turning = [], {}, defaultdict(list), 0
    for path in sorted((sets / name / 'trajectories').glob('*/*/trajectory.json')):
        doc = json.loads(path.read_text())
        rid, same = doc['trajectory_id'], (doc['correction'].get('same_state') or {}).get('id')
        if same:
            group_of[rid] = same
            members[same].append(rid)
        with np.load(path.with_name('motion.npz'), allow_pickle=False) as file:
            time, phases, joints = file['time_s'], file['phase'], file['joint_positions_rad']
        first = int(np.searchsorted(np.rint(time / .002), doc['correction']['decision_tick']))
        closes = np.flatnonzero(phases[first:] == 'close')
        if not len(closes):
            continue
        ways = [closing_way(planner.rotation(arm.site(q)[3:])) for q in joints[first:first + int(closes[0]) + 1]]
        course = np.degrees(np.cumsum([0., *(signed(a, b) for a, b in zip(ways, ways[1:]))]))
        half = course[min(15, len(course) - 1)]
        if abs(course[-1]) > 15:
            turning += 1
            if half / course[-1] < -.05 and abs(half) >= 2:
                wrong.append(rid)
    whole = sorted({other for rid in wrong for other in (members[group_of[rid]] if rid in group_of else [rid])})
    leave[name], itself[name] = whole, wrong
    print(f'{name}: {len(wrong)} go the wrong way of {turning} that turn; left out with their groups {len(whole)}', flush=True)
out.write_text(json.dumps(dict(why=' '.join(__doc__.split('\n\n')[1].split()), leave_out=leave, wrong_themselves=itself), indent=1))
print('together', sum(map(len, leave.values())))
