"""little_way.py's question for DAgger corrections: which answers hardly come nearer in the half second a policy carries out. usage: little_way_dagger.py DATA RESULTS_DIR...   (writes RESULTS_DIR/little-way.json)

Only those in use.txt: begins 25 to 50 mm from where the jaws close and comes less than 4 mm nearer in 0.5 s. Turning ones (the hand's attitude changes by over 8 degrees until the closing) and others are counted apart.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.grasp_continuation import turn_between

data = Path(sys.argv[1])
demo_recorder.engine(wheels=data / 'engine')
arm = planner.Arm(str(data / 'robot' / ROBOT))
for results in map(Path, sys.argv[2:]):
    used, rows = {line.split()[0] for line in (results / 'use.txt').read_text().splitlines() if line.strip()}, []
    for row in map(json.loads, (results / 'rows.jsonl').read_text().splitlines()):
        if row['id'] not in used:
            continue
        with np.load(Path(row['folder']) / 'motion.npz') as motion:
            joints, phases = motion['tick_joint_positions_rad'].astype(float), motion['tick_phase']
        begin = json.loads((Path(row['folder']) / 'trajectory.json').read_text())['correction']['decision_tick']
        closes = np.flatnonzero(phases[begin:] == 'close')
        end = min(len(joints) - 1, begin + int(closes[0]) if len(closes) else len(joints) - 1)
        here, later, there = (arm.site(joints[min(k, len(joints) - 1)]) for k in (begin, begin + 250, end))
        away = float(np.linalg.norm(there[:3] - here[:3])) * 1e3
        rows.append(dict(id=row['id'], kind=row['kind'], away_mm=round(away, 1), nearer_mm=round(away - float(np.linalg.norm(there[:3] - later[:3])) * 1e3, 1), turn_deg=round(math.degrees(turn_between(here[3:], there[3:])), 1), closes_s=round((end - begin) * .002, 2)))
    near = [row for row in rows if 25 <= row['away_mm'] <= 50]
    little = [row for row in near if row['nearer_mm'] < 4]
    (results / 'little-way.json').write_text(json.dumps(dict(rule='begins 25 to 50 mm from where the jaws close, comes less than 4 mm nearer in 0.5 s', recordings=[row['id'] for row in little], rows=rows), indent=1))
    print(f"{results.name}: {len(rows)} in use of {len(used)}, {len(near)} begin 25 to 50 mm away, {len(little)} of them hardly come nearer ({sum(row['turn_deg'] > 8 for row in little)} turn, {sum(row['kind'] == 'as recorded' for row in little)} as recorded); close after {np.median([row['closes_s'] for row in little]) if little else 0:.2f} s")
