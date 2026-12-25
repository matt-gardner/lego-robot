"""Distribution of the motion in a new set beside ordinary recordings. usage: shape_table.py DATA SET_TRAJECTORIES ORDINARY_ROWS OUT

ORDINARY_ROWS is compare_motion.py's file. Not paired by pile: many new piles have no ordinary grasp. 10/50/90% of each.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

import compare_motion

data, folder, before, out = map(Path, sys.argv[1:5])
compare_motion.begin(str(data / 'robot' / compare_motion.ROBOT_FILE))
new = [row for path in sorted(folder.glob('*/traj_*')) if (row := compare_motion.measure((path, 'new')))]
out.write_text(json.dumps(new))
old = json.loads(before.read_text())
sides = {'ordinary': [r for r in old if r['kind'] == 'ordinary'], 'direct, round one': [r for r in old if r['kind'] != 'ordinary'], 'as recorded': [r for r in new if r['way'] == 'as recorded'],
         'new, low hands': [r for r in new if r['way'] != 'as recorded']}
for rows in sides.values():
    for row in rows:
        row['tilt_deg'] = 90 - row['axes'][2]
print({name: len(rows) for name, rows in sides.items()}, Counter(r['way'] for r in new))
names = ['slowest_on_the_way', 'speed_100', 'speed_60', 'speed_50', 'speed_30', 'speed_10', 'height_100', 'height_80', 'height_60', 'height_50', 'height_30', 'turn_60', 'turn_50', 'turn_30', 'left_100', 'left_60', 'left_40', 'pause_s', 'tilt_deg', 'jaw_100', 'jaw_50',
         'jaw_open_deg', 'jaw_fastest_deg_s', 'aside_mm', 'above_centre_mm', 'close_to_lift_s', 'lift_mm']
print(f'{"":20s}' + ''.join(f'{name:>34s}' for name in sides))
for name in names:
    line = f'{name:20s}'
    for rows in sides.values():
        values = [r[name] for r in rows if r.get(name) is not None]
        line += f'{"-":>34s}' if len(values) < 5 else ' ' + f'{" / ".join(f"{v:.1f}" for v in np.percentile(values, [10, 50, 90]))} (n={len(values)})'.rjust(33)
    print(line)
