"""Answers that turn the hand first and hardly come nearer in the half second a policy carries out. usage: little_way.py DATA OUT.json SCENES.json...

For every recording of the scenes: how far the hand is from where it closes (``away_mm``), how much nearer it is half a second later (``nearer_mm``), and when the jaws close.
OUT names those that turn, begin 25 to 50 mm away and come less than 4 mm nearer, and gives all rows.
"""
import json
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder

AWAY, LEAST, TICKS = (25., 50.), 4., 250

data, out, lists = Path(sys.argv[1]), Path(sys.argv[2]), [Path(name) for name in sys.argv[3:]]
demo_recorder.engine(wheels=data / 'engine')
arm, rows, seen = planner.Arm(str(data / 'robot' / ROBOT)), [], set()
for path in lists:
    for scene in json.loads(path.read_text())['scenes']:
        for entry in scene['recordings']:
            if entry['id'] in seen:
                continue
            seen.add(entry['id'])
            begin = json.loads((Path(entry['folder']) / 'trajectory.json').read_text())['correction']['decision_tick']
            with np.load(Path(entry['folder']) / 'motion.npz') as motion:
                joints = motion['tick_joint_positions_rad'].astype(float)
            end = min(len(joints) - 1, begin + round(entry['closes_s'] / .002))
            here, later, there = (arm.site(joints[min(k, len(joints) - 1)])[:3] * 1e3 for k in (begin, begin + TICKS, end))
            away = float(np.linalg.norm(there - here))
            rows.append(dict(list=path.stem, scene=scene['scene'], kind=scene.get('kind', 'turned'), id=entry['id'], folder=entry['folder'], stay=bool(entry['stay']), need_deg=entry['need_deg'], closes_s=entry['closes_s'],
                             away_mm=round(away, 1), nearer_mm=round(away - float(np.linalg.norm(there - later)), 1), lower_mm=round(float(here[2] - later[2]), 1)))
little = [row for row in rows if not row['stay'] and AWAY[0] <= row['away_mm'] <= AWAY[1] and row['nearer_mm'] < LEAST]
out.write_text(json.dumps(dict(rule=f'turns, begins {AWAY[0]:.0f} to {AWAY[1]:.0f} mm from where it closes and comes less than {LEAST:.0f} mm nearer in 0.5 s', recordings=[row['id'] for row in little], scenes=sorted({row['scene'] for row in little}), rows=rows), indent=1))
print(len(rows), 'recordings;', len(little), 'come hardly nearer, in', len({row['scene'] for row in little}), 'scenes')
for name in [path.stem for path in lists]:
    for low, high in ((0, 25), AWAY, (50, 80), (80, 200)):
        for stay in (True, False):
            some = [row for row in rows if row['list'] == name and low <= row['away_mm'] < high and row['stay'] == stay]
            if some:
                print(f"{name:22} {low:3.0f}-{high:3.0f} mm {'stay' if stay else 'turn'}: {len(some):4}, nearer 10/50/90% {np.percentile([row['nearer_mm'] for row in some], [10, 50, 90]).round(1)}, under {LEAST:.0f} mm {sum(row['nearer_mm'] < LEAST for row in some)}, closes after {np.median([row['closes_s'] for row in some]):.2f} s")
