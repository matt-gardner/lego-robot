"""Is "comes down early" a fault of the motion, or only a low start? usage: audit_early.py DATA AUDIT_DIR DROP.json --out OUT.json [--processes 3]

For every correction the rule names for coming down early, and for as many others that start as high: height of the hand over its closing height at the start; turn and level way still to go at 10, 5 and 3 mm;
how far the told piece moves before the jaws begin to close, and how far any other piece does; and the share of the turn that is done while the hand sinks from the start to 5 mm.
"""
import argparse
from collections import defaultdict
import json
import math
import multiprocessing
from pathlib import Path

import place_error
import numpy as np

from arrival import arrived
from audit_table import family
from turned_near_piece import between, closing_way
from so101 import arm_planner as planner

STEP = 10


def one(job):
    folder = Path(job['folder'])
    doc = json.loads((folder / 'trajectory.json').read_text())
    begin, target = doc['correction']['decision_tick'], doc['command']['target_index']
    with np.load(folder / 'motion.npz') as file:
        phases, joints, bodies, times = (file[key] for key in ('tick_phase', 'tick_joint_positions_rad', 'body_poses_xyz_wxyz', 'time_s'))
        phases = arrived(phases, file['requested_joint_targets_rad'])
    close = begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
    hands = np.array([place_error.ARM.site(joints[t].astype(float)) for t in [*range(begin, close, STEP), close]])
    end, up = hands[-1], (hands[:, 2] - hands[-1, 2]) * 1e3
    way = closing_way(planner.rotation(end[3:]))
    turn = np.array([math.degrees(between(closing_way(planner.rotation(hand[3:])), way)) for hand in hands])
    level = np.linalg.norm(hands[:, :2] - end[:2], axis=1) * 1e3
    row = dict(set=job['set'], folder=folder.name, early=job['early'], start_up=float(up[0]), start_turn=float(turn[0]), start_level=float(level[0]))
    for mm in (10, 5, 3):
        k = int(np.argmax(up < mm))
        row[f'turn_{mm}'], row[f'level_{mm}'] = float(turn[k]), float(level[k])
    first, last = (int(np.searchsorted(times, t * .002)) for t in (begin, close))
    moved = np.linalg.norm(bodies[min(last, len(bodies) - 1), :, :3] - bodies[min(first, len(bodies) - 1), :, :3], axis=1) * 1e3
    row.update(piece=float(moved[target]), others=float(np.delete(moved, target).max(initial=0.)))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('drop', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=3)
    args = parser.parse_args()
    named = {key for name, some in json.loads(args.drop.read_text()).items() if not name.startswith('ordinary') for key, words in some.items() if 'comes down early' in words}
    could = {row['folder_name'] for line in (args.folder / 'corrections.jsonl').read_text().splitlines() for row in [json.loads(line)] if 'low_turn' in (row.get('manners') or {})}
    jobs = [dict(job, early=Path(job['folder']).name in named) for job in json.loads((args.folder / 'corrections-final.json').read_text()) if Path(job['folder']).name in could]
    rest = [job for job in jobs if not job['early']]
    jobs = [job for job in jobs if job['early']] + [rest[k] for k in np.random.default_rng(1).permutation(len(rest))[:len(named)]]
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
        rows = pool.map(one, jobs, chunksize=10)
    args.out.write_text(json.dumps(rows))
    q = lambda v: np.percentile(v, [25, 50, 75]).round(1).tolist()
    groups = defaultdict(list)
    for row in rows:
        groups['named ' if row['early'] else 'others', 'all'].append(row)
        groups['named ' if row['early'] else 'others', family(row['set'])].append(row)
    for (which, name), some in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        if len(some) < 20:
            continue
        still = lambda mm: np.mean([row[f'turn_{mm}'] > 10 or row[f'level_{mm}'] > 8 for row in some])
        print(f"{name:<15} {which} n {len(some):>5}  starts {q([r['start_up'] for r in some])} mm up, under 15 mm {np.mean([r['start_up'] < 15 for r in some]):4.0%}; over 10 deg or 8 mm to go at 10/5/3 mm: {still(10):4.0%} {still(5):4.0%} {still(3):4.0%}; "
              f"told piece moved over 1 mm before closing {np.mean([r['piece'] > 1 for r in some]):4.0%}, over 3 mm {np.mean([r['piece'] > 3 for r in some]):4.0%}; another over 3 mm {np.mean([r['others'] > 3 for r in some]):4.0%}")


if __name__ == '__main__':
    main()
