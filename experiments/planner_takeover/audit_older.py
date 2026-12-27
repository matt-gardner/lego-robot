"""The rules of the grasp audit (list B) for corrections that were not in the audited collection. usage: audit_older.py DATA ROWS.json OUT.jsonl [--processes 1]

ROWS: ``[{id, trajectory, root}]``, root a folder below the exchange. Goes on where it stopped. Rules as in look_first_audit.py: out of place, early, through itself, behind (over 20 degrees).
Not looked at: what audit_visible.py asks, and scenes of which only one lie would be left.
"""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import traceback

import place_error
import numpy as np

from audit_early import one as early
from audit_rows import manners
from from_rest import Judge
from so101.trajectory_data import load_trajectory

HOME = Path('/mnt/data/lego-planner-takeover')


def study(job):
    folder = HOME / job['root'] / 'trajectories' / job['trajectory']
    recording = load_trajectory(folder, piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    begin, phases, named = recording.doc['correction']['decision_tick'], recording['tick_phase'], []
    orders, joints = recording['requested_joint_targets_rad'].astype(float), recording['tick_joint_positions_rad'].astype(float)
    applied = recording['applied_joint_targets_rad'].astype(float)
    behind = float(np.degrees(np.abs(applied[begin:, :5] - joints[begin + 1:begin + 1 + len(applied) - begin, :5])).max())
    shut = np.flatnonzero(phases[begin:] == 'close')
    if len(shut) and shut[0]:
        close = begin + int(shut[0])
        way, down = manners(recording, begin, close, Judge(recording, recording.command['target_index']), len(phases) - 1), early(dict(folder=str(folder), set='', early=False))
        if way['off_level'] is not None and (np.hypot(way['off_level'], way['off_high']) > 4 or way['off_turn'] > 10):
            named.append('closes out of place')
        first_look = way.get('low_turn') is not None and (way['low_turn'] > 10 or way['low_level'] > 8)  # List A; list B then asks at 3 mm, or for a pushed piece.
        if first_look and (down['turn_3'] > 10 or down['level_3'] > 8 or down['piece'] > 3):
            named.append('comes down early')
    if not place_error.ARM.passes_itself(orders[begin::25]):
        named.append('through the arm itself')
    if behind > 20:
        named.append('over 20 degrees behind')
    return dict(id=job['id'], named=named, behind=behind)


def one(job):
    try:
        return study(job)
    except Exception:
        return dict(id=job['id'], error=traceback.format_exc()[-300:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('rows', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=1)
    args = parser.parse_args()
    read = lambda: [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    done = {row['id'] for row in read() if 'error' not in row}
    jobs = [row for row in json.loads(args.rows.read_text()) if row['id'] not in done]
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,), maxtasksperchild=200) as pool, args.out.open('a') as file:
        for row in pool.imap_unordered(one, jobs, chunksize=2):
            file.write(json.dumps(row) + '\n')
            file.flush()
    rows = {row['id']: row for row in read()}.values()
    print(len(rows), 'corrections;', sum('error' in row for row in rows), 'errors; named', sum(bool(row.get('named')) for row in rows), Counter(word for row in rows for word in row.get('named', ())))


if __name__ == '__main__':
    main()
