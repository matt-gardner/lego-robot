"""Does the turn after the piece comes into view bring the hand nearer to the right angle? usage: turn_gain.py DATA FIRST_ERROR.jsonl NAME=FOLDER ...

need   how far the wrist roll would still have had to turn from where it stood when the piece was first in view, to be right at the first closing (against the grasp that is nearest and fits THEN)
did    how far it turned. A hand that reads the angle has did = need: slope 1. One that does not read it has slope 0. Half a turn is the same grip, so need is within 90 degrees either way.
"""
import json
import math
from pathlib import Path
import sys

import place_error
import numpy as np

from so101 import arm_planner as planner
from so101.demo_recorder import DT
from turned_near_piece import closing_way

place_error.begin(Path(sys.argv[1]))
arm, folders, rows = place_error.ARM, dict(item.split('=', 1) for item in sys.argv[3:]), []
wrap = lambda angle: (angle + 90) % 180 - 90
facing = lambda q: math.degrees(closing_way(planner.rotation(arm.site(q)[3:])))
for row in map(json.loads, Path(sys.argv[2]).read_text().splitlines()):
    sees = next((look for look in row.get('looks', ()) if look['pixels'] >= 150), None)
    if not sees or not row['closings'] or not row['close'] or row['run'] not in folders:
        continue
    folder = Path(folders[row['run']])
    with np.load(folder / 'motion' / f"{row['attempt']}.npz") as motion, np.load(folder / 'decisions' / f"{row['attempt']}.npz") as plans:
        joints, starts = motion['tick_joint_positions_rad'].astype(float), plans['time_s']
    first = round(float(starts[0]) / DT)
    close, seen = joints[first + round(row['first_close'] / DT)], joints[round(float(starts[sees['k']]) / DT)]
    stayed, begun = close.copy(), close.copy()
    stayed[4], begun[4] = seen[4], joints[first][4]
    did = wrap(facing(close) - facing(stayed))
    rows.append(dict(success=row['success'], level=row['close']['level'], turn=row['close']['turn'], did=did, need=wrap(did - row['close']['turn']), start=abs(wrap(facing(begun) - facing(close) + row['close']['turn'])), s=sees['s']))
q = lambda values: '/'.join(f'{v:.0f}' for v in np.percentile(np.abs(values), [25, 50, 75]))
for name, some in (('all', rows), ('succeeded', [row for row in rows if row['success']]), ('failed', [row for row in rows if not row['success']]), ('need 20 to 70', [row for row in rows if 20 <= abs(row['need']) <= 70])):
    need, did, turn = (np.array([row[key] for row in some]) for key in ('need', 'did', 'turn'))
    draws = np.random.default_rng(0).integers(0, len(some), (2000, len(some)))
    slope = lambda k: float((need[k] * did[k]).sum() / (need[k] ** 2).sum())
    low, high = np.percentile([slope(k) for k in draws], [2.5, 97.5])
    print(f"{name} {len(some)}: roll as at the start {q([row['start'] for row in some])} off, as when first seen {q(need)} off, at the closing {q(turn)} off; turned after seeing {q(did)}; slope did on need {slope(np.arange(len(some))):.2f} ({low:.2f} to {high:.2f}); right direction {np.mean(need * did > 0):.0%}; nearer than without turning by over 5 degrees {np.mean(np.abs(turn) < np.abs(need) - 5):.0%}, farther {np.mean(np.abs(turn) > np.abs(need) + 5):.0%}")
