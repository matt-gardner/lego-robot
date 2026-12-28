"""The look-first grasps that pass today's audit: how many, from which piles, and what their windows ask for. usage: look_first_windows.py DATA AUDIT_DIR OUT.json

A window begins at a camera frame from the first one with the piece in view (their own ``seen_tick``) until the jaws begin to close. Over the 50 planned rows (1.67 s, cut at the closing) the ordered wrist roll goes at most so far from the present one:
stay under 3 degrees, turn 15 or more, between neither. ``share_*`` counts windows, as a loader that draws them evenly would.
heap       the told piece does not lie free on the table with 1.5 mm of room all around
frames     {recording id: [seen frame, closing frame, number of stay windows, number of turn windows]}
"""
import json
from pathlib import Path
import sys

import place_error
import numpy as np

from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
from turn_data import lies_free


def main():
    data, audit = Path(sys.argv[1]), Path(sys.argv[2])
    place_error.begin(data)
    rows = [json.loads(line) for line in (audit / 'rows.jsonl').read_text().splitlines()]
    out = []
    for row in rows:
        if 'error' in row or row['named']:
            continue
        recording = load_trajectory(Path(row['folder']), piles=data / 'piles', robots=data / 'robot')
        entry, told, ticks = recording.doc['correction'], np.degrees(recording['requested_joint_targets_rad'][:, 4].astype(float)), recording.observation_ticks
        begin = entry['decision_tick']
        close = begin + int(np.flatnonzero(recording['tick_phase'][begin:] == 'close')[0])
        seen = (entry['tries'][-1].get('look') or {}).get('seen_tick')
        frames = np.flatnonzero((ticks >= (begin if seen is None else seen)) & (ticks < close))
        ahead = np.array([np.abs(told[ticks[k]:min(close, ticks[k] + 833) + 1:16] - told[ticks[k]]).max() for k in frames])
        free = lies_free(planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][frames[0]].astype(float), recording.static_boxes), row['target']) if len(frames) else None
        out.append(dict(id=row['id'], set=row['set'], folder=row['folder'], pile=row['pile'], pieces=row['pieces'], heap=not free, seen_known=seen is not None, frames=[int(frames[0]), int(frames[-1]) + 1, int((ahead < 3).sum()), int((ahead >= 15).sum())] if len(frames) else None, windows=len(frames),
                        turn_seen=round(float(told[close] - told[ticks[frames[0]]]), 1) if len(frames) else None))
    Path(sys.argv[3]).write_text(json.dumps(out, indent=0))
    for name in sorted({row['set'] for row in out}):
        for heap in (None, True, False):
            some = [row for row in out if row['set'] == name and row['windows'] and heap in (None, row['heap'])]
            if some:
                n = sum(row['windows'] for row in some)
                stay, turn = (sum(row['frames'][k] for row in some) for k in (2, 3))
                print(f"{name} {'all' if heap is None else 'in a heap or beside others' if heap else 'free on the table'}: {len(some)} recordings, {len({row['pile'] for row in some})} piles; windows {n}: stay {stay / n:.0%}, turn {turn / n:.0%}; recordings that turn 15 degrees or more after seeing {np.mean([abs(row['turn_seen']) >= 15 for row in some]):.0%}, pieces in the pile {np.median([row['pieces'] for row in some]):.0f}")


if __name__ == '__main__':
    main()
