"""Does the hand turn before the piece can be seen? usage: audit_when_seen.py DATA AUDIT_DIR [--count 150] [--processes 3]

Ordinary grasp recordings, moments of the audit rows: pixels of the told piece in the wrist picture (planner's view) against the turn still to go to the final grasp and the hand's distance from the piece.
"""
import argparse
from collections import defaultdict
import json
import multiprocessing
from pathlib import Path

import place_error
import numpy as np

from audit_table import wrap
from audit_twins import SEEN, look


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--count', type=int, default=150)
    parser.add_argument('--processes', type=int, default=3)
    args = parser.parse_args()
    where = {Path(job['folder']).name: job['folder'] for job in json.loads((args.folder / 'ordinary.json').read_text())}
    whole = defaultdict(list)
    for line in (args.folder / 'ordinary.jsonl').read_text().splitlines():
        row = json.loads(line)
        if 'error' not in row:
            whole[row['folder_name']].append(row)
    names = sorted(whole)
    names = [names[k] for k in np.random.default_rng(3).permutation(len(names))[:args.count]]
    jobs = [(where[name], row['tick']) for name in names for row in whole[name]]
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
        views = dict(zip(jobs, pool.map(look, jobs, chunksize=8)))
    first = []
    table = defaultdict(list)
    for name in names:
        rows, seen_at = whole[name], None
        end = rows[-1]
        for row in rows:
            view = views[where[name], row['tick']]
            if 'error' in view:
                continue
            left = abs(float(wrap(row['facing'] - end['facing'])))
            seconds = (end['tick'] - row['tick']) * .002
            table[round(seconds * 2) / 2].append((view['pixels'] >= SEEN, left, view['away']))
            if seen_at is None and view['pixels'] >= SEEN:
                seen_at = seconds, left, abs(float(wrap(rows[0]['facing'] - end['facing']))), view['away']
        first.append(seen_at)
    got = np.array([row for row in first if row])
    q = lambda v: np.percentile(v, [10, 25, 50, 75, 90]).round(1).tolist()
    print(len(first), 'recordings; the piece is never in view in', sum(row is None for row in first))
    print('at the first moment in view: seconds before closing', q(got[:, 0]), '; turn still to go, deg', q(got[:, 1]), '; turn at the beginning', q(got[:, 2]), '; level distance, mm', q(got[:, 3]))
    turning = got[got[:, 2] > 30]
    print(f'of {len(turning)} that turn over 30 deg: share of the turn already done when the piece comes into view', (100 * (1 - turning[:, 1] / turning[:, 2])).round().astype(int).tolist() and q(100 * (1 - turning[:, 1] / turning[:, 2])))
    for seconds, some in sorted(table.items(), reverse=True):
        some = np.array(some, float)
        if len(some) >= 20:
            print(f'  {seconds:.1f} s before closing: in view {some[:, 0].mean():4.0%}, turn to go {np.percentile(some[:, 1], [50, 90]).round(1).tolist()} deg, {np.median(some[:, 2]):.0f} mm away  ({len(some)})')


if __name__ == '__main__':
    main()
