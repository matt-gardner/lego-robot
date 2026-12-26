"""How much of the finger tips meets the piece when the jaws close? usage: audit_edge.py DATA LIST.json ... --out OUT.json [--processes 4]

Seen along the way the jaws close, the piece covers a stretch at right angles to it, level. The tips are taken as WIDE mm wide around the hand's middle. ``cover`` is the covered part of the tips over the most that this
piece could cover, 0 to 1: under a half the piece is held by its edge. ``middle`` is how far the hand is from the piece's middle on that line, mm. A lift that worked says nothing about either.
"""
import argparse
from collections import defaultdict
import json
import multiprocessing
from pathlib import Path

import place_error
import numpy as np

from audit_table import family
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

WIDE = 10.
DEEP = .012  # Metres above and below the hand in which the piece can meet the tips.


def study(job):
    recording = load_trajectory(Path(job['folder']), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    entry, target, phases = recording.doc.get('correction'), recording.command['target_index'], recording['tick_phase']
    begin = entry['decision_tick'] if entry else 0
    shut = np.flatnonzero(phases[begin:] == 'close')
    if not len(shut):
        return None
    close = begin + int(shut[0])
    k = int(np.searchsorted(recording.observation_ticks, close, side='right')) - 1
    cloud = planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][k].astype(float), recording.static_boxes).clouds[target]
    hand = place_error.ARM.site(recording['joint_positions_rad'][k].astype(float))
    way = planner.rotation(hand[3:])[:2, 0]
    way = way / np.linalg.norm(way)
    level = cloud[np.abs(cloud[:, 2] - hand[2]) < DEEP]
    level = level if len(level) > 20 else cloud
    across = ((level[:, :2] - hand[:2]) @ np.array([-way[1], way[0]])) * 1e3
    low, high = across.min(), across.max()
    covered = max(0., min(high, WIDE / 2) - max(low, -WIDE / 2))
    return dict(set=job['set'], folder=job['folder'], kind=(entry or {}).get('kind'), cover=float(covered / min(WIDE, max(1e-6, high - low))), middle=float(abs(low + high) / 2), long=float(high - low))


def one(job):
    try:
        return study(job)
    except Exception as error:
        return dict(set=job['set'], folder=job['folder'], error=repr(error)[:120])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('lists', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=4)
    args = parser.parse_args()
    jobs = [job for path in args.lists for job in json.loads(path.read_text())]
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
        found = [row for row in pool.imap_unordered(one, jobs, chunksize=20) if row]
    rows = [row for row in found if 'error' not in row]
    print(len(jobs), 'recordings,', len(rows), 'measured,', len(found) - len(rows), 'errors', [row['error'] for row in found if 'error' in row][:2])
    args.out.write_text(json.dumps(rows))
    for title, label in (('BY FAMILY', lambda row: family(row['set'])), ('BY KIND OF ANSWER', lambda row: str(row['kind'])), ('BY SET', lambda row: row['set'])):
        print(f"\n{title:<52}     n  under half  under a quarter  from the middle, mm 50/95%")
        groups = defaultdict(list)
        for row in rows:
            groups[label(row)].append(row)
        for name, some in sorted(groups.items()):
            if len(some) >= 20:
                cover, middle = np.array([row['cover'] for row in some]), [row['middle'] for row in some]
                print(f"{name:<52} {len(some):>5}  {np.mean(cover < .5):8.1%}    {np.mean(cover < .25):8.1%}         {np.percentile(middle, 50):4.1f} {np.percentile(middle, 95):5.1f}")


if __name__ == '__main__':
    main()
