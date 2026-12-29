"""The first decisive error of every attempt at a grasp. usage: first_error.py run DATA OUT.jsonl NAME=FOLDER [NAME=FOLDER ...] [--command grasp] [--kind whole] [--processes 1]     goes on where it stopped
                                                                first_error.py table OUT.jsonl [--level 4] [--turn 10] [--high 4]

FOLDER is a collection (attempts.jsonl, motion, decisions) of training piles, never a test: what fails there must not choose the next corrections. No simulation, no image: what is in the picture is asked by rays. Everything up to the first order to shut the jaws (below grasping.SHUT), or up to the end without one.
Fixed on 28 Dec before any row was seen, in this order; the first that fits counts:
e  grasped and lost      the piece's lowest point rises 5 mm over where it lay
b  not seen              at no decision 150 pixels (320x240) of the piece; or lost: fewer in each of the last 3 decisions, and the hand is no longer than 15/15 mm from a fitting grasp in none of them
c  blocked               at the first closing (or for the last second without one) the hand is held up (its order 4 mm or more under it, still for 0.1 s) within 15 mm beside the nearest fitting grasp
a  wrong place           at the first closing over --level mm beside the nearest fitting grasp or over --turn degrees off it; a: turn, place or both. Without a closing: the hand never comes so near
d  wrong moment          place and turn right, but over --high mm above or under the grasp; or it never closes although it stood right; or it pushed the piece over 3 mm before
r  right and yet not     all of it right, but the piece is not lifted
n  no grasp known        no fitting grasp is found where the piece lies then
For a: ``aim`` is where a plan leads (the row that shuts the jaws, or its last one) against the grasp nearest to that. ``best`` is the plan made when the most of the piece was seen, among those that shut the jaws; ``last`` the last plan before the closing.
If the best one leads outside the same limits, the error is in the plan; if it leads right, in what came after.
"""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import signal
import traceback

import place_error
import numpy as np

from crowded import neighbour_touch
from from_rest import Judge
from own_attempts import held_up, lift_tick
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory

PIXELS = 600  # Of 640x480: 150 of 320x240.


def limited(judge, now, q, seconds=20.):
    """``judge``, or 'slow': where no grasp fits, one look can take minutes."""
    def enough(*_):
        raise TimeoutError
    before = signal.signal(signal.SIGPROF, enough)
    signal.setitimer(signal.ITIMER_PROF, seconds)
    try:
        return judge(now, q)
    except TimeoutError:
        return 'slow'
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, before)


def study(job):
    folder, line, arm = Path(job['folder']), job['line'], place_error.ARM
    recording = load_trajectory(place_error.DATA / 'trajectories' / line['trajectory'], piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    with np.load(folder / 'motion' / f"{line['attempt']}.npz") as file, np.load(folder / 'decisions' / f"{line['attempt']}.npz") as plans:
        motion = {key: file[key] for key in ('time_s', 'body_poses_xyz_wxyz', 'requested_joint_targets_rad', 'tick_joint_positions_rad')}
        starts, ways = plans['time_s'], plans['plan_rad'].astype(float)
    times, poses, told, joints = motion['time_s'], motion['body_poses_xyz_wxyz'].astype(float), motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float)
    target, first = line['target'], round(float(starts[0]) / DT)
    part, judge = recording.pile.part_bytes[target], Judge(recording, target)
    surface = planner.surface_points(part)
    frame = lambda tick: min(len(times) - 1, int(np.searchsorted(times, tick * DT - 1e-6)))
    shut = told[first:, 5] < grasping.SHUT
    begins = [first + int(k) for k in np.flatnonzero(shut & ~np.r_[True, shut[:-1]])]  # Jaws that are shut from the start on, as in some starts from the arm's home, do not close then.
    until = begins[0] if begins else len(told) - 1
    ticks = [round(float(start) / DT) for start in starts]
    known, slow = [k for k, tick in enumerate(ticks) if tick <= until], []

    def against(tick, q):
        now = poses[frame(tick)]
        cloud = surface @ planner.rotation(now[target, 3:]).T + now[target, :3]
        if np.linalg.norm(cloud - arm.site(q)[:3], axis=1).min() > .07:
            return None
        at = limited(judge, now, q)
        slow.append(at == 'slow')
        return at and at != 'slow' and {key: round(float(at[key]), 1) for key in ('level', 'high', 'turn', 'away')} or None
    seen = planner.WristViewAside(arm, planner.Scene(recording.pile.part_bytes, poses[frame(first)], recording.static_boxes)).each_pixels([(joints[ticks[k]], poses[frame(ticks[k])]) for k in known], target)
    looks, shuts = [], [grasping.shut(ways[k]) for k in known]
    judged = set(range(len(known)))
    if job['quick']:  # First with the piece in view, two later, the best seen plan that shuts, the last three; without a closing also every third.
        sees = [n for n, pixels in enumerate(seen) if pixels >= PIXELS]
        judged = {*sees[:1], *(n + 2 for n in sees[:1] if n + 2 < len(known)), *range(max(0, len(known) - 3), len(known)), *sorted((n for n in sees if shuts[n] is not None), key=lambda n: -seen[n])[:1], *(() if begins else range(0, len(known), 3))}
        begun = neighbour_touch(line['outcome']['touches']['rows'], target, first, until, .25 / DT)
        judged |= {n for n in range(len(known)) if begun is not None and ticks[known[n]] <= begun and (n + 2 >= len(known) or ticks[known[n + 2]] > begun)}  # The last two before a neighbour is touched for long.
    def close_by(tick, q):
        now = poses[frame(tick)]
        return bool(np.linalg.norm(surface @ planner.rotation(now[target, 3:]).T + now[target, :3] - arm.site(q)[:3], axis=1).min() <= .07)
    for n, (k, pixels, row) in enumerate(zip(known, seen, shuts)):
        looks.append(dict(k=k, s=round((ticks[k] - first) * DT, 2), pixels=int(pixels) // 4, judged=n in judged, near=close_by(ticks[k], joints[ticks[k]]), shuts=None if row is None else int(row), hand=against(ticks[k], joints[ticks[k]]) if n in judged else None, aim=against(ticks[k], ways[k][-1 if row is None else row]) if n in judged else None, roll_to=round(float(np.degrees(ways[k][-1 if row is None else row, 4])), 1), roll=round(float(np.degrees(joints[ticks[k], 4])), 1),
                          held=held_up(arm, told, joints, ticks[k])))
    where = poses[:, target, :3]
    lifted = lift_tick(motion, part, target)
    return dict(run=job['run'], attempt=line['attempt'], start=line['start'], repeat=line['repeat'], kind=line['kind'], command=line['command'], pile=line['pile'], target=target, success=bool(line['success']), furthest=line['outcome']['furthest'], pieces=poses.shape[1], closings=len(begins), first_close=round((until - first) * DT, 2) if begins else None,
                length=round((len(told) - first) * DT, 1), close=against(until, joints[until]) if begins else None, held=held_up(arm, told, joints, until), held_second=bool(np.mean([held_up(arm, told, joints, tick) for tick in range(max(first, until - 500), until + 1, 50)]) > .5),
                pushed=round(float(np.linalg.norm(where[frame(until)] - where[frame(first)]) * 1e3), 1), lifted=None if lifted is None else round((lifted - first) * DT, 2), slow=sum(slow), looks=looks)


def one(job):
    try:
        return study(job)
    except Exception:
        return dict(run=job['run'], attempt=job['line']['attempt'], error=traceback.format_exc()[-500:])


def near(at, level, high=15.):
    return bool(at and at['level'] <= level and abs(at['high']) <= high)


def verdict(row, level=4., turn=10., high=4.):
    """(letter, detail)"""
    looks, at = row['looks'], row['close']
    if row['lifted'] is not None:
        return 'e', 'lifted'
    if not any(look['pixels'] >= 150 for look in looks):
        return 'b', 'never seen'
    if all(look['pixels'] < 150 and not near(look['hand'], 15) for look in looks[-3:]):
        return 'b', 'lost'
    if row['closings']:
        if row['held'] and at and at['level'] <= 15:
            return 'c', 'at the closing'
        if at is None:
            return 'n', 'or over 70 mm away'
        off, turned = at['level'] > level, abs(at['turn']) > turn
        if off or turned:
            return 'a', 'place and turn' if off and turned else 'place' if off else 'turn'
        if abs(at['high']) > high:
            return 'd', 'too high' if at['high'] > 0 else 'too low'
        return ('d', 'pushed before') if row['pushed'] > 3 else ('r', 'right')
    if row['held_second'] and near(looks[-1]['hand'], 15, 70):
        return 'c', 'never closes'
    if any(near(look['hand'], level, high) and abs(look['hand']['turn']) <= turn for look in looks):
        return 'd', 'never closes'
    if not any(look['hand'] for look in looks):
        return 'a', 'never near'
    return 'a', 'never right, no closing'


def outside(at, level, turn):
    return at is None or at['level'] > level or abs(at['turn']) > turn


def table(rows, level, turn, high):
    q = lambda values: '/'.join(f'{x:.1f}' for x in np.percentile(values, [25, 50, 75])) if len(values) else '-'
    for run in sorted({row['run'] for row in rows}):
        some = [row for row in rows if row['run'] == run]
        lost = [(row, *verdict(row, level, turn, high)) for row in some if not row['success']]
        print(f"\n{run}: {len(some)} attempts, {len(some) - len(lost)} successes, {len(lost)} failed:", ', '.join(f'{letter} {count} ({count / max(1, len(lost)):.0%})' for letter, count in sorted(Counter(letter for _, letter, _ in lost).items())))
        print('  ', Counter(f'{letter} {detail}' for _, letter, detail in lost).most_common())
        good = [row for row in some if row['success'] and row['close']]
        print(f"   successes at the first closing: beside {q([row['close']['level'] for row in good])}, turn {q([abs(row['close']['turn']) for row in good])}, high {q([row['close']['high'] for row in good])}; outside the limits {np.mean([outside(row['close'], level, turn) for row in good] or [0]):.0%}")
        for name, group in (('a', [row for row, letter, _ in lost if letter == 'a']), ('successes', good)):
            plans = [[look for look in row['looks'] if look['shuts'] is not None and look['pixels'] >= 150] for row in group]
            best = [(row, max(looks, key=lambda look: look['pixels']), looks[-1]) for row, looks in zip(group, plans) if looks]
            print(f"   {name}: {len(group)}; with a plan that shuts and sees the piece {len(best)}; the best seen one leads outside {sum(outside(look['aim'], level, turn) for _, look, _ in best)}, the last one {sum(outside(look['aim'], level, turn) for _, _, look in best)}; "
                  f"best aim beside {q([look['aim']['level'] for _, look, _ in best if look['aim']])}, turn {q([abs(look['aim']['turn']) for _, look, _ in best if look['aim']])}, pixels {q([look['pixels'] for _, look, _ in best])}; at the closing beside {q([row['close']['level'] for row in group if row['close']])}, turn {q([abs(row['close']['turn']) for row in group if row['close']])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=('run', 'table'))
    parser.add_argument('paths', nargs='+')
    parser.add_argument('--command')
    parser.add_argument('--kind', help='only starts whose kind has this word')
    parser.add_argument('--only', type=Path, help='attempts, one a line')
    parser.add_argument('--quick', action='store_true', help='measure the hand and the plan only at the decisions the tables need')
    parser.add_argument('--processes', type=int, default=1)
    parser.add_argument('--level', type=float, default=4.)
    parser.add_argument('--turn', type=float, default=10.)
    parser.add_argument('--high', type=float, default=4.)
    args = parser.parse_args()
    if args.what == 'table':
        rows = [json.loads(line) for line in Path(args.paths[0]).read_text().splitlines()]
        print('errors', sum('error' in row for row in rows), next((row['error'] for row in rows if 'error' in row), ''))
        return table([row for row in rows if 'error' not in row], args.level, args.turn, args.high)
    data, out = Path(args.paths[0]), Path(args.paths[1])
    done = {(row['run'], row['attempt']) for line in (out.read_text().splitlines() if out.exists() else ()) for row in [json.loads(line)] if 'error' not in row}
    only, jobs = args.only and set(args.only.read_text().split()), []
    for name, folder in (item.split('=', 1) for item in args.paths[2:]):
        for line in map(json.loads, (Path(folder) / 'attempts.jsonl').read_text().rpartition('\n')[0].splitlines()):
            if args.command in (None, line['command']) and (args.kind or '') in line['kind'] and line.get('motion', True) and (name, line['attempt']) not in done and (not only or line['attempt'] in only):
                jobs.append(dict(run=name, folder=folder, line=line, quick=args.quick))
    print(len(jobs), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (data,), maxtasksperchild=40) as pool, out.open('a') as file:
        for row in pool.imap_unordered(one, jobs):
            file.write(json.dumps(row) + '\n')
            file.flush()


if __name__ == '__main__':
    main()
