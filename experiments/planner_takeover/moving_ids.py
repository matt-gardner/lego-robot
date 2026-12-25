"""Which published corrections begin with a moving hand. usage: moving_ids.py DATA SETS OUT_FOLDER NAME ...

Writes OUT_FOLDER/NAME.json, a list of trajectory ids for remake_corrections.py --ids: speed 20 mm/s or more at the decision, and not
merely closing and lifting. Whether such a hand touches something is seen only when the state is repeated.
"""
import json
from pathlib import Path
import sys

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import DT
from so101.grasp_continuation import IN_PLACE

data, sets, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
demo_recorder.engine(wheels=data / 'engine')
arm = planner.Arm(str(data / 'robot' / ROBOT))
for name in sys.argv[4:]:
    ids, paths = [], sorted((sets / name / 'trajectories').glob('*/*/trajectory.json'))
    for path in paths:
        correction = json.loads(path.read_text())['correction']
        if correction['kind'] == 'carry on':
            continue
        tick = correction['decision_tick']
        with np.load(path.with_name('motion.npz'), allow_pickle=False) as file:
            joints = file['tick_joint_positions_rad']
        now, before = (arm.site(joints[k])[:3] for k in (tick, max(0, tick - round(.05 / DT) + 1)))
        if np.linalg.norm(now - before) / .05 >= IN_PLACE[3]:
            ids.append(path.parent.name)
    (out / f'{name}.json').write_text(json.dumps(ids))
    print(name, len(ids), 'of', len(paths), 'begin with a moving hand', flush=True)
