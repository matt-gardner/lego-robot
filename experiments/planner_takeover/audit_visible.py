"""Is the told piece in the wrist picture at the decision? usage: audit_visible.py DATA LIST.json --out OUT.json [--processes 5]

Counts the pixels of the told piece with the planner's own view (collision shapes; pieces and fingers hide what is behind them), not with the training renderer. ``--check SHEETS_DIR`` compares with the sheets' renders.
"""
import argparse
from collections import defaultdict
import json
import multiprocessing
from pathlib import Path

import place_error
import numpy as np

from audit_table import LOOKING, family
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

LEAST = 20


def one(job):
    try:
        recording = load_trajectory(Path(job['folder']), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
        k = int(np.searchsorted(recording.observation_ticks, recording.doc['correction']['decision_tick'], side='right')) - 1
        scene = planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][k].astype(float), recording.static_boxes)
        pixels = planner.WristViewAside(place_error.ARM, scene).seen(recording['joint_positions_rad'][k].astype(float), scene.poses)
        return dict(set=job['set'], folder=job['folder'], pixels=int(pixels[recording.command['target_index']]))
    except Exception as error:
        return dict(set=job['set'], folder=job['folder'], error=repr(error)[:150])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('list', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--check', type=Path)
    parser.add_argument('--processes', type=int, default=5)
    args = parser.parse_args()
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
        found = list(pool.imap_unordered(one, json.loads(args.list.read_text()), chunksize=20))
    args.out.write_text(json.dumps(found))
    rows, errors = [row for row in found if 'error' not in row], [row for row in found if 'error' in row]
    print(len(rows), 'measured;', len(errors), 'errors', [row['error'] for row in errors][:2])
    if args.check:
        seen = {row['folder']: row['pixels'] for row in rows}
        pairs = [(tile['pixels'], seen[tile['folder']]) for path in args.check.glob('*.json') for tile in json.loads(path.read_text()) if tile['folder'] in seen]
        print('against the sheets,', len(pairs), 'tiles: both see', sum(a >= LEAST and b >= LEAST for a, b in pairs), 'neither', sum(a < LEAST and b < LEAST for a, b in pairs), 'only the render', sum(a >= LEAST > b for a, b in pairs), 'only this count', sum(a < LEAST <= b for a, b in pairs))
    for label in (lambda row: family(row['set']), lambda row: row['set']):
        groups = defaultdict(list)
        for row in rows:
            groups[label(row)].append(row['pixels'])
        print(f"\n{'':<52}     n  not in view   middle count")
        for name, some in sorted(groups.items()):
            some = np.array(some)
            print(f"{name:<52} {len(some):>5}  {(some < LEAST).sum():>5} {np.mean(some < LEAST):6.1%}  {np.median(some):6.0f}  {'the rule asks for view' if name.startswith(LOOKING) else ''}")


if __name__ == '__main__':
    main()
