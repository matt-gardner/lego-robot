"""Old grasps beside the new "look first, then turn" ones. usage: look_first_sheets.py CHECK.json OUT_PREFIX [FIRST_NUMBER]      (with the scratch copy whose renderer uses LLVM)

A row for each start. Left the old recording 1.2 s before its jaws close, right the new one at the frame at which the piece counts as seen; tiles as in audit_sheets.py.
"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import audit_sheets
from collect_trajectories import ROBOT
import drjit as dr
from so101.demo_recorder import DT

EACH = 5


def main():
    dr.set_thread_count(3)
    audit_sheets.ROBOT = ROBOT
    tiles, load, rows = audit_sheets.Tile(audit_sheets.HOME / 'data'), audit_sheets.load_trajectory, []
    first_number = int(sys.argv[3]) if len(sys.argv) > 3 else 1  # The renderer dies without a word in long runs, so give it a few rows at a time.
    for number, row in enumerate((row for row in json.loads(Path(sys.argv[1]).read_text()) if 'saved' in row), first_number):
        old = audit_sheets.HOME / 'data' / 'trajectories' / row['name']
        recording = load(old, piles=tiles.data / 'piles', robots=tiles.data / 'robot')
        close = int(np.flatnonzero(recording['tick_phase'] == 'close')[0])
        left, _ = tiles.draw(old, dict(tick=close - round(1.2 / DT), title=f"{number} OLD {row['name'][5:9]}", line=f"closes after {row['old_s']:.1f} s, wrist turns {row['old_turn']:.0f} deg"))

        def at_seen(folder, **more):
            found = load(folder, **more)
            found.doc['correction'] = dict(found.doc['correction'], decision_tick=found.doc['correction']['decision_tick'] + round(row['seen_s'] / DT))
            return found
        audit_sheets.load_trajectory = at_seen
        right, _ = tiles.draw(Path(row['saved']), dict(title=f'{number} NEW, when seen', line=f"seen {row['seen_s']:.1f} s, closes {row['closes_s']:.1f} s, wrist turns {row['turn']:.0f} deg, all after"))
        audit_sheets.load_trajectory = load
        rows.append(np.hstack([left, np.full((len(left), 12, 3), 0, np.uint8), right]))
    for page, first in enumerate(range(0, len(rows), EACH), 1):
        path = f'{sys.argv[2]}-{page}.png'
        cv2.imwrite(path, cv2.cvtColor(np.vstack(rows[first:first + EACH]), cv2.COLOR_RGB2BGR))
        print(path)


if __name__ == '__main__':
    main()
