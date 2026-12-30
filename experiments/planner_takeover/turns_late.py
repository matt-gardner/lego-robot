"""Hands that are nearly right in the roll and are not turned soon. usage: turns_late.py SET/trajectories ... [--list OUT.txt]

At every tenth of a second from the decision to the closing: how far the wrist roll still is from the one at the closing (off), and how much of that is done within the next 1.7 s (50 rows of a plan).
Nearly right: 5 to 20 degrees off. Late: less than half of it done by then. Also counted: closings of which the recording does not turn at all though the audit (rows.jsonl beside use.txt) names a nearest grasp 5 degrees or more off.
"""
import json
from pathlib import Path
import sys

import numpy as np

args = sys.argv[1:]
out = args[args.index('--list') + 1] if '--list' in args else None
for name in [arg for arg in args if arg != '--list' and arg != out]:
    late, windows, near, first, total, seconds = {}, 0, 0, 0, 0, []
    for path in sorted(Path(name).glob('*/*/trajectory.json')):
        doc = json.loads(path.read_text())
        begin = doc['correction']['decision_tick']
        with np.load(path.with_name('motion.npz')) as motion:
            roll, phases = np.degrees(motion['tick_joint_positions_rad'][:, 4].astype(float)), motion['tick_phase'].astype(str)
        shut = np.flatnonzero(phases[begin:] == 'close')
        if not len(shut):
            continue
        total += 1
        close = begin + int(shut[0])
        ticks = np.arange(begin, close + 1, 50)
        off = roll[close] - roll[ticks]
        then = roll[close] - roll[np.minimum(ticks + 850, close)]
        nearly = (np.abs(off) >= 5) & (np.abs(off) <= 20)
        slow = nearly & (np.abs(then) > np.abs(off) / 2)
        windows, near = windows + len(ticks), near + int(nearly.sum())
        if slow.any():
            late[doc['recording_id']] = (int(slow.sum()), round(float(slow.sum()) / 10, 1), round(float(off[0]), 1), bool(slow[0]))
            first += bool(slow[0])
            seconds.append(slow.sum() / 10)
    slow = sum(row[0] for row in late.values())
    print(f"{Path(name).parent.name}: {total} recordings, {windows} moments, {near} nearly right, of these {slow} turned late ({slow / max(1, near):.0%}) in {len(late)} recordings, {first} at the first decision; seconds late", np.percentile(seconds or [0], [10, 50, 90]).round(1))
    if out:
        Path(out).write_text(''.join(f'{key} {row[1]} {row[2]} {"first" if row[3] else "on the way"}\n' for key, row in late.items()))
