"""What against_recordings.py found. usage: against_recordings_table.py DATA OUT

Orders of the planner minus those of the recording from the same state, after 0.5, 1 and 1.63 s (the last row a policy learns):
turn (of the hand's heading, all the way round, and of the way its jaws close, where half a turn is the same), level distance, height; and seconds until the jaws close.
"""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder

BANDS, ROWS = (0, 5, 20, 50, 100, 200, 1000), (15, 30, 49)
NEAR = .010, 20.  # Metres and degrees: the same grasp.


def heading(site):
    turn = planner.rotation(site[3:])
    return math.degrees(math.atan2(turn[1, 0], turn[0, 0]))


def whole(a, b):
    return (b - a + 180) % 360 - 180


def half(a, b):
    return (b - a + 90) % 180 - 90


def choice(a, b):
    """How grasp ``b`` differs from grasp ``a``."""
    way, turned, apart = abs(half(heading(a), heading(b))), abs(whole(heading(a), heading(b))), np.linalg.norm(np.subtract(a[:3], b[:3]))
    if way > NEAR[1]:
        return 'other sides'
    if turned > 90:
        return 'jaws swapped'
    return 'same' if apart <= NEAR[0] else 'same sides, other place'


def three(values):
    return '/'.join(f'{v:.1f}' for v in np.percentile(values, [10, 50, 90])) if len(values) else '-'


def compare(arm, theirs, ours):
    """Each difference of the orders in rows ROWS."""
    found = []
    for row in ROWS:
        a, b = arm.site(theirs[row]), arm.site(ours[row])
        found.append((whole(heading(a), heading(b)), half(heading(a), heading(b)), np.linalg.norm(b[:2] - a[:2]) * 1e3, (b[2] - a[2]) * 1e3, math.degrees(ours[row][5] - theirs[row][5])))
    return np.array(found)


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    demo_recorder.engine(wheels=data / 'engine')
    arm = planner.Arm(str(data / 'robot' / ROBOT))
    rows = [json.loads(path.read_text()) for path in sorted(out.glob('pile_*.json'))]
    print(len(rows), 'states;', sum('none' in row for row in rows), 'without such a moment;', len(list(out.glob('*.failed'))), 'errors; engine off by at most', max(row['off_rad'] for row in rows if 'none' not in row), 'rad')
    rows = [row for row in rows if 'none' not in row]
    print('touching something:', sum(row['touches'] > 0 for row in rows))
    for answer in ('now', 'told', 'older'):
        print(f'\n===== {answer}')
        for band in range(-1, len(BANDS) - 1):
            some = [row for row in rows if band in (-1, row['band'])]
            good = [row for row in some if row['answers'][answer]['success']]
            if not good:
                continue
            kinds = Counter(row['answers'][answer]['kind'] for row in good)
            choices = {row['name']: choice(row['grasp'], row['answers'][answer]['grasp']) for row in good}
            print(f"-- {'all' if band < 0 else f'{BANDS[band]}-{BANDS[band + 1]} mm'}: {len(good)} of {len(some)} answered {dict(kinds)}; grasp {dict(Counter(choices.values()))}")
            for words, part in (('all', good), ('same grasp', [row for row in good if choices[row['name']] == 'same'])):
                if not part:
                    continue
                apart = np.array([compare(arm, kept['recording'], kept[answer]) for row in part for kept in [np.load(out / f"{row['name']}.npz")]])
                later = [row['answers'][answer]['closes_s'] - row['closes_s'] for row in part]
                within = np.mean((np.abs(apart[:, 1, 0]) <= 7) & (np.hypot(apart[:, 1, 2], apart[:, 1, 3]) <= 5))
                print(f'   {words} ({len(part)}): closes later by {three(later)} s; within 7 deg and 5 mm after 1 s {within:.0%}')
                for k, frame in enumerate(ROWS):
                    print(f'      {frame / 30:.2f} s: |turn| {three(np.abs(apart[:, k, 0]))}  |jaw line| {three(np.abs(apart[:, k, 1]))} deg; level {three(apart[:, k, 2])}; height {three(apart[:, k, 3])} mm; jaws {three(apart[:, k, 4])} deg')


if __name__ == '__main__':
    main()
