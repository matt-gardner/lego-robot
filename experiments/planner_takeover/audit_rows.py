"""One row for every decision of the training data: what the model is given in numbers, what it is asked to do, and how the motion goes on.

usage: audit_rows.py DATA LIST.json OUT.jsonl [--processes 4]

LIST: ``[{set, folder}]``. A correction gives one row, at its decision; an ordinary recording one every half second from the beginning of its approach to its closing, ``manners`` only in the first.
numbers   joints of the last four frames, the last order, ``live_amodal.sight`` of the told piece
answer    of the 50 orders that are learned from there: hand's way after 0.5 and 1.67 s (mm, robot frame), turn after 0.5 s, 1.67 s and until the jaws close (degrees, added up), jaws after 0.5 s,
          and in which row they are first told to shut (None: not within the plan). ``facing``: direction in which the jaws close, seen from above, now and at the end of the plan (degrees, same after 180);
          with a hand tilted far from upright (``tilt``), as at rest, turns say nothing, only ``facing_end`` does
truth     the nearest fitting grasp at the decision, as from_rest.Judge gives it: what somebody who sees the piece's lie could know
manners   of the measured motion from there to the closing; see ``manners``
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import EVERY, at_frames  # First: sets thread counts before numpy.
import numpy as np
from scipy.spatial.transform import Rotation

import height_readable
import place_error
from from_rest import Judge
from so101 import arm_planner as planner
from so101 import grasp_continuation as continuation
from so101.control_model.live_amodal import sight
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turned_near_piece import between, closing_way

STEP = 10  # Ticks between looks at the measured motion: 20 ms.


def turns(hands):
    ways = [closing_way(planner.rotation(hand[3:])) for hand in hands]
    return np.degrees(np.cumsum([0., *((b - a + math.pi / 2) % math.pi - math.pi / 2 for a, b in zip(ways, ways[1:]))]))


def manners(recording, tick, close, judge, last):
    """``last``: the last tick to look at. Lengths in mm, degrees, seconds.

    pause      longest time under 5 mm/s and 5 degrees/s, after the first 0.3 s and before the closing
    detour     length of the hand's way over the straight distance (None under 15 mm)
    rise       how much higher than at the start the hand gets on its way
    low_turn, low_level   turn and level way still to go when the hand is first within 10 mm of the height at which it closes (None if it starts there)
    off_*      the hand against the nearest fitting grasp when the jaws begin to close
    slides     level way of the hand in the 0.3 s after that
    peak       greatest speed, mm/s;  step: greatest change of an order within one camera frame, degrees, without the jaws
    """
    joints, told = recording['tick_joint_positions_rad'], recording['requested_joint_targets_rad']
    ticks = np.arange(tick, close + 1, STEP)
    hands = np.array([place_error.ARM.site(joints[t].astype(float)) for t in ticks])
    end, course = place_error.ARM.site(joints[close].astype(float)), turns(hands)
    speed = np.linalg.norm(np.diff(hands[:, :3], axis=0), axis=1) * 1e3 / (STEP * DT)
    rate = np.abs(np.diff(course)) / (STEP * DT)
    smooth = lambda v: np.convolve(v, np.ones(5) / 5, 'same') if len(v) > 5 else v
    still, longest, run = (smooth(speed) < 5) & (smooth(rate) < 5), 0, 0
    for k in range(15, len(still)):
        run = run + 1 if still[k] else 0
        longest = max(longest, run)
    straight = np.linalg.norm(end[:3] - hands[0, :3]) * 1e3
    low, out = int(np.argmax(hands[:, 2] - end[2] < .010)), {}
    if hands[0, 2] - end[2] >= .010:
        out.update(low_turn=float(np.degrees(between(closing_way(planner.rotation(hands[low, 3:])), closing_way(planner.rotation(end[3:]))))), low_level=float(np.linalg.norm(hands[low, :2] - end[:2]) * 1e3))
    frame = int(np.searchsorted(recording.observation_ticks, close, side='right')) - 1
    at = judge(recording['body_poses_xyz_wxyz'][frame].astype(float), joints[close])
    later = place_error.ARM.site(joints[min(last, close + 150)].astype(float))
    orders = told[tick:close:round(1 / 30 / DT), :5]
    return dict(out, closes_s=(close - tick) * DT, pause=longest * STEP * DT, detour=float(speed.sum() * STEP * DT / straight) if straight > 15 else None, straight=float(straight), rise=float((hands[:, 2].max() - hands[0, 2]) * 1e3),
                off_level=at and at['level'], off_high=at and at['high'], off_turn=at and abs(at['turn']), slides=float(np.linalg.norm(later[:2] - end[:2]) * 1e3), peak=float(smooth(speed).max(initial=0.)),
                mean_speed=float(speed.mean()) if len(speed) else 0., step=float(np.degrees(np.abs(np.diff(orders, axis=0)).max(initial=0.))))


def decision(recording, tick, judge, target, points):
    arm, k = place_error.ARM, int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
    joints, told = recording['joint_positions_rad'], recording['requested_joint_targets_rad']
    poses = recording['body_poses_xyz_wxyz'][k].astype(float)
    turn = Rotation.from_quat(np.roll(poses[target, 3:], -1)).as_matrix()
    link = recording['arm_poses_xyz_wxyz'][k, height_readable.RIG['link']].astype(float)
    frame = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix()
    seen = sight(points @ turn.T + poses[target, :3], turn @ ((points.min(0) + points.max(0)) / 2) + poses[target, :3], link[:3] + frame @ height_readable.RIG['pos'], frame @ np.asarray(height_readable.RIG['rot']))
    before = np.asarray(recording['applied_joint_targets_rad'][max(0, tick - 1)], float)
    plan = at_frames(told, tick, 50)
    here = arm.site(joints[k].astype(float))
    hands = np.array([here, *(arm.site(plan[i]) for i in (4, 9, 14, 21, 28, 35, 42, 49))])
    course, shut = turns(hands), continuation.shut(plan)
    tilts = [float(np.degrees(np.arccos(np.clip(planner.rotation(hand[3:])[2, 2], -1, 1)))) for hand in (here, hands[-1])]
    tilts = [min(t, 180 - t) for t in tilts]
    truth = judge(poses, joints[k])
    return dict(tick=int(tick), frame=k, history=[[round(float(v), 5) for v in joints[max(0, k - back)]] for back in (3, 2, 1, 0)], order=[round(float(v), 5) for v in before], sight=[round(float(v), 5) for v in seen],
                way_half=((hands[3, :3] - here[:3]) * 1e3).round(1).tolist(), way_end=((hands[-1, :3] - here[:3]) * 1e3).round(1).tolist(), turn_half=float(course[3]), turn_end=float(course[-1]),
                tilt=tilts[0], tilt_end=tilts[1], facing=float(np.degrees(closing_way(planner.rotation(here[3:])))), facing_end=float(np.degrees(closing_way(planner.rotation(hands[-1, 3:])))),
                jaws_half=float(np.degrees(plan[14, 5] - before[5])), jaw=float(np.degrees(joints[k][5])), shuts=None if shut is None else int(shut), truth=truth and {key: truth[key] for key in ('away', 'level', 'high', 'turn')})


def study(job):
    recording = load_trajectory(Path(job['folder']), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    entry, target, phases = recording.doc.get('correction'), recording.command['target_index'], recording['tick_phase']
    if recording.command['phrase'] != 'grasp':
        return []
    begin = entry['decision_tick'] if entry else int(np.flatnonzero(phases == 'approach')[0])
    shut = np.flatnonzero(phases[begin:] == 'close')
    held = not len(shut)  # The jaws have closed already and the answer is to go on.
    if held and not entry:
        return [dict(set=job['set'], id=recording.doc['trajectory_id'], error='never closes')]
    close, judge = begin + (0 if held else int(shut[0])), Judge(recording, target)
    first = recording['body_poses_xyz_wxyz'][0, target].astype(float)
    cloud = planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][0].astype(float), recording.static_boxes).clouds[target]
    points = (cloud - first[:3]) @ Rotation.from_quat(np.roll(first[3:], -1)).as_matrix()
    whole = dict(set=job['set'], id=recording.doc['trajectory_id'], pile=recording.doc['pile_id'], target=int(target), held=held)
    if entry and not job.get('whole'):  # ``whole``: a correction from the very start, looked at like a recording.
        group = (entry.get('same_state') or entry.get('turned') or entry.get('closing') or {})
        whole.update(kind=entry.get('kind'), moment=entry.get('moment'), made=entry.get('made'), group=group.get('id') if isinstance(group, dict) else None, lie=(entry.get('turned') or {}).get('lie'))
        ticks = [begin]
    else:
        ticks = [int(t) for t in recording.observation_ticks if begin <= t <= close][3::EVERY] + [close]
    rows = [dict(whole, **decision(recording, tick, judge, target, points)) for tick in ticks]
    if not held:
        end = place_error.ARM.site(recording['tick_joint_positions_rad'][close].astype(float))
        for row in rows:
            row.update(grasp_facing=float(np.degrees(closing_way(planner.rotation(end[3:])))), grasp_mm=((end[:3] - first[:3]) * 1e3).round(1).tolist())  # From the piece's origin.
        rows[0]['manners'] = manners(recording, begin, close, judge, len(phases) - 1)
    return rows


def one(job):
    try:
        return study(job)
    except Exception:
        return [dict(set=job['set'], folder=job['folder'], error=traceback.format_exc()[-500:])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('list', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=4)
    args = parser.parse_args()
    done = {json.loads(line)['folder_name'] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    jobs = [job for job in json.loads(args.list.read_text()) if Path(job['folder']).name not in done]
    print(len(jobs), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, height_readable.begin, (args.data,), maxtasksperchild=150) as pool, args.out.open('a') as file:
        for number, (job, rows) in enumerate(pool.imap_unordered(both, jobs, chunksize=2)):
            for row in rows:
                file.write(json.dumps(dict(row, folder_name=Path(job['folder']).name)) + '\n')
            if number % 500 == 499:
                file.flush()
                print(number + 1, flush=True)


def both(job):
    return job, one(job)


if __name__ == '__main__':
    main()
