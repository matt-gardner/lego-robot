"""How much wrist roll do training windows ask for when the hand is right already? usage: roll_when_right.py DATA OUT.json NAME=LIST [NAME=LIST ...] [--old COLLECTION_ROOT] [--each 300] [--processes 2]

LIST is a results folder with use.txt and kinds.json next to its recordings (use.json holds the folders), or FILE.txt with recordings (folder per line). --old draws grasps and places from a collection's older sets. No simulation.
Every 1/6 s from the decision to 0.3 s before the first closing (jaws open), where the hand is at most 15 mm beside and above the nearest fitting grasp and turned at most 5 degrees off it (the pieces as they lie then):
asked   the ordered roll at the closing, or 50 rows on if that is sooner, less the roll measured now: what the policy is taught to plan. Degrees, without sign in the tables.
turn    the hand against the nearest fitting grasp; own: against where this recording closes. If own is much larger than turn, the planner goes to another grasp than the nearest one.
start   at the decision only: speed of the roll (degrees per second over the last 0.1 s) and how far its order is ahead.
"""
import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path

import place_error
import numpy as np

from closing_windows import HOST, ROW
from from_rest import Judge
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.trajectory_data import load_trajectory
from turned_near_piece import between, closing_way


def one(job):
    folder = Path(job['folder'])
    if folder.is_symlink():
        folder = Path(os.readlink(folder).replace(HOST, str(place_error.DATA.parent) + '/'))
    recording, arm = load_trajectory(folder, piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot'), place_error.ARM
    told, joints, bodies, times = recording['requested_joint_targets_rad'].astype(float), recording['tick_joint_positions_rad'].astype(float), recording['body_poses_xyz_wxyz'].astype(float), recording['time_s']
    begin, target = recording.doc['correction']['decision_tick'], recording.command['target_index']
    shut = told[begin:, 5] < grasping.SHUT
    opened = np.flatnonzero(~shut)
    if not len(opened) or not shut[opened[0]:].any():
        return dict(job, looks=None)
    free = begin + int(opened[0])
    close = free + int(np.argmax(shut[free - begin:]))
    end, judge = closing_way(planner.rotation(arm.site(joints[close])[3:])), Judge(recording, target)
    surface, looks = planner.surface_points(recording.pile.part_bytes[target]), []
    for tick in np.arange(begin, close - 150, 5 * ROW).round().astype(int):
        if tick < free:
            continue
        pose, hand = bodies[min(len(bodies) - 1, int(np.searchsorted(times, tick * .002 - 1e-6)))], arm.site(joints[tick])
        if np.linalg.norm(surface @ planner.rotation(pose[target, 3:]).T + pose[target, :3] - hand[:3], axis=1).min() > .07:
            continue
        at = judge(pose, joints[tick])
        if at and at['level'] <= 15 and at['high'] <= 15 and abs(at['turn']) <= 5:
            aim = min(close, int(tick + 49 * ROW))
            looks.append(dict(first=bool(tick == begin), s=round((close - tick) * .002, 2), turn=round(abs(at['turn']), 1), own=round(math.degrees(between(closing_way(planner.rotation(hand[3:])), end)), 1), asked=round(math.degrees(told[aim, 4] - joints[tick, 4]), 1), high=round(at['high'], 1), level=round(at['level'], 1)))
    return dict(job, looks=looks, roll_speed=round(math.degrees(joints[begin, 4] - joints[max(0, begin - 50), 4]) / .1, 1), ahead=round(math.degrees(told[begin - 1, 4] - joints[begin, 4]), 1))


def show(name, rows):
    some = [row for row in rows if row.get('looks')]
    looks = [dict(look, row=n) for n, row in enumerate(some) for look in row['looks']]
    if not looks:
        print(f'{name}: {len(rows)} recordings, none right already')
        return
    q = lambda values: '/'.join(f'{x:.1f}' for x in np.percentile(values, [50, 75, 90]))
    asked = np.abs([look['asked'] for look in looks])
    each = [np.mean([abs(look['asked']) for look in row['looks']]) for row in some]
    starts = [look for look in looks if look['first']]
    print(f"{name}: {len(rows)} recordings, {len(some)} with such windows, {len(looks)} windows; asked: mean {asked.mean():.1f}, 50/75/90% {q(asked)}, mean of the recordings' means {np.mean(each):.1f}, over 5 degrees {np.mean(asked > 5):.0%}, over 15 {np.mean(asked > 15):.0%}; off the nearest grasp {q([look['turn'] for look in looks])}, off its own closing {q([look['own'] for look in looks])}, over 15: {np.mean([look['own'] > 15 for look in looks]):.0%}"
          + (f"; at the decision {len(starts)}: asked mean {np.mean([abs(look['asked']) for look in starts]):.1f}, {q([abs(look['asked']) for look in starts])}" if starts else '') + f"; roll speed at the decision {q(np.abs([row['roll_speed'] for row in some]))} deg/s, order ahead {q(np.abs([row['ahead'] for row in some]))} deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('lists', nargs='*')
    parser.add_argument('--old', type=Path)
    parser.add_argument('--each', type=int, default=300)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    jobs, rng = [], np.random.default_rng(1)
    for item in args.lists:
        name, _, place = item.partition('=')
        if place.endswith('.txt'):
            jobs += [dict(group=name, kind='', folder=line) for line in Path(place).read_text().split('\n') if line]
            continue
        kinds, use, names = json.loads((Path(place) / 'kinds.json').read_text()), json.loads((Path(place) / 'use.json').read_text()), (Path(place) / 'use.txt').read_text().split()
        jobs += [dict(group=name, kind=kinds[key], folder=use[key]['folder']) for key in names if 'held up' not in kinds[key]]
    if args.old:
        report, groups = json.loads((args.old / 'sft/revisions' / json.loads((args.old / 'sft/CURRENT.json').read_text())['revision'] / 'collection.json').read_text()), {}
        for key, entry in report['corrections'].items():
            row = report['recordings'][key]
            if row['command'] in ('grasp', 'place'):
                groups.setdefault(f"old {row['command']}, {entry['moment']}", []).append(str(args.old / 'trajectories' / row['trajectory']))
        rng.shuffle(old := [dict(group='old', kind=name, folder=some[i]) for name, some in sorted(groups.items()) for i in rng.permutation(len(some))[:args.each]])
        jobs += old  # In a drawn order, so that a run that is stopped has some of every kind.
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool, args.out.with_suffix('.jsonl').open('w') as file:
        rows = []
        for row in pool.imap(one, jobs, chunksize=2):
            rows.append(row)
            file.write(json.dumps(row) + '\n')
            file.flush()
    args.out.write_text(json.dumps(rows))
    for name in dict.fromkeys(row['group'] for row in rows):
        some = [row for row in rows if row['group'] == name]
        show(name, some)
        for kind in sorted({row['kind'] for row in some if row['kind']}):
            show('   ' + kind, [row for row in some if row['kind'] == kind])


if __name__ == '__main__':
    main()
