"""What the hand does differently in two runs of a test on the same starts. usage: compare_runs.py DATA RUN_A RUN_B OUT.json [--processes 2] [--first N]

RUN is a collection's folder (attempts.jsonl, motion, decisions); attempts are paired by start and repeat. No simulation. Per attempt, from the hand-over to the policy on:
closings       how often the jaws are told to shut (below grasping.SHUT), and when first (s)
at_close       the hand against the nearest fitting grasp when first told to shut: level, high (mm, + is above), turn (degrees); None if none fits any more
pushed         how far the told piece has moved by then, or by the end if the jaws never shut (mm)
nearest        the nearest the hand ever comes to a fitting grasp before the first closing, over the decisions: level, high, turn there
last3          without a closing: way of the hand over the last 3 s (mm), height over the piece's centre and distance beside it at the end
plans          per decision up to the first closing: does the plan shut the jaws, and where its last row, or the row that shuts, lies against the grasp
"""
import argparse
import json
import multiprocessing
from pathlib import Path

import place_error
import numpy as np

from first_approach import near
from from_rest import Judge
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory


def short(at):
    return at and dict(level=round(at['level'], 1), high=round(at['high'], 1), turn=round(abs(at['turn']), 1), away=round(at['away'], 1))


def one(job):
    folder, line = Path(job['folder']), job['line']
    recording, arm = load_trajectory(place_error.DATA / 'trajectories' / line['trajectory'], piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot'), place_error.ARM
    with np.load(folder / 'motion' / f"{line['attempt']}.npz") as file, np.load(folder / 'decisions' / f"{line['attempt']}.npz") as plans:
        times, poses, told, joints = file['time_s'], file['body_poses_xyz_wxyz'].astype(float), file['requested_joint_targets_rad'].astype(float), file['tick_joint_positions_rad'].astype(float)
        starts, ways = plans['time_s'], plans['plan_rad'].astype(float)
    target, first = line['target'], round(float(starts[0]) / DT)
    judge, frame = Judge(recording, target), lambda tick: min(len(times) - 1, int(np.searchsorted(times, tick * DT - 1e-6)))
    shut = told[first:, 5] < grasping.SHUT
    begins = [first + int(k) for k in np.flatnonzero(shut & ~np.r_[False, shut[:-1]])]
    until = begins[0] if begins else len(told) - 1
    piece = lambda tick: poses[frame(tick), target, :3]
    moved = lambda tick: float(np.linalg.norm(piece(tick) - piece(first)) * 1e3)
    out = dict(run=job['run'], attempt=line['attempt'], start=line['start'], repeat=line['repeat'], kind=line['kind'], pile=line['pile'], success=bool(line['success']), furthest=line['outcome']['furthest'], lift=line['outcome']['progress']['most_lift_mm'],
               closings=len(begins), first_close=round((until - first) * DT, 2) if begins else None, at_close=short(judge(poses[frame(until)], joints[until])) if begins and not job['near_only'] and not job['hands_only'] else None, pushed=round(moved(until), 1), length=round((len(told) - first) * DT, 1))
    looks, surface = [], planner.surface_points(recording.pile.part_bytes[target])
    for start, plan in zip(starts, ways):
        tick = round(float(start) / DT)
        if tick > until:
            break
        row = grasping.shut(plan)
        now = poses[frame(tick)]
        if job['hands_only']:  # A grasp lies in or right beside the piece: farther than 40 mm from its surface the hand is not near one, and needs no search.
            cloud = surface @ planner.rotation(now[target, 3:]).T + now[target, :3]
            apart = np.linalg.norm(cloud - arm.site(joints[tick])[:3], axis=1).min()
            looks.append(dict(s=round((tick - first) * DT, 2), shuts=row, hand=short(judge(now, joints[tick])) if apart < .04 else None))
            continue
        if job['near_only']:
            looks.append(dict(s=round((tick - first) * DT, 2), shuts=row, hand=short(judge(now, joints[tick]))))
            if near(dict(plans=looks[-1:])) is not None:
                break
            continue
        looks.append(dict(s=round((tick - first) * DT, 2), shuts=row, roll=round(float(np.degrees(joints[tick, 4])), 1), roll_to=round(float(np.degrees(plan[-1 if row is None else row, 4])), 1), hand=short(judge(now, joints[tick])), aim=short(judge(now, plan[-1 if row is None else row])), moved=round(moved(tick), 1)))
    near_ = [look['hand'] for look in looks if look['hand']]
    out.update(plans=looks, nearest=min(near_, key=lambda at: at['away']) if near_ else None)
    if not begins:
        hands = np.array([arm.site(q)[:3] for q in joints[-1500::50]]) * 1e3
        off = hands[-1] - piece(len(told) - 1) * 1e3
        out['last3'] = dict(way=round(float(np.linalg.norm(np.diff(hands, axis=0), axis=1).sum()), 1), span=round(float(np.linalg.norm(np.ptp(hands, axis=0))), 1), high=round(float(off[2]), 1), beside=round(float(np.hypot(*off[:2])), 1))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('runs', nargs='+', help='FOLDER or NAME=FOLDER')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    parser.add_argument('--first', type=int)
    parser.add_argument('--command', help='only attempts of this command')
    parser.add_argument('--near-only', action='store_true', help='only what first_approach.py needs: looks no further than the first approach')
    parser.add_argument('--hands-only', action='store_true', help='every decision up to the first closing, but only where the hand is; null where it is far from the piece')
    args = parser.parse_args()
    lines = lambda run: [line for line in map(json.loads, (run / 'attempts.jsonl').read_text().rpartition('\n')[0].splitlines()) if args.command in (None, line['command']) and line.get('motion', True)]
    named = [(name, Path(folder)) if folder else (Path(name).name, Path(name)) for name, _, folder in (run.partition('=') for run in args.runs)]
    jobs = [dict(run=name, folder=str(run), line=line, near_only=args.near_only, hands_only=args.hands_only) for name, run in named for line in sorted(lines(run), key=lambda line: (line['start'], line['repeat']))[:args.first]]
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
        rows = pool.map(one, jobs, chunksize=2)
    args.out.write_text(json.dumps(rows))


if __name__ == '__main__':
    main()
