"""Why a hand is too high when its jaws are first told to shut. usage: height_why.py DATA OUT.json --attempts FOLDER ... [--ordinary 300] [--processes 7]

All heights in mm against one place, the nearest fitting grasp at that moment. For every attempt:
hand, order        where the hand is and where its last order would put it; ordinary recordings keep the order lower than the hand by a constant amount, which takes out the arm's sag
aims               for the plans of the last six decisions before: where each would have its jaws shut (``shut``; None if it does not), its lowest order (``low``) and its order 0.5 s on (``half``), and how long before
touching           what the hand's links touch then, by replay in the engine: the piece, other pieces, the table
piece              its height, how far its lowest point is above the table, and the grasp's height above the table
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import PATIENT_S, advance, read_attempts  # First: sets thread counts before numpy.
import numpy as np

import place_error
from against_recordings import closing
from collect_trajectories import ROBOT, reserved_piles
from other_targets import evaluation_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory


def begin(data):
    demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
    place_error.begin(data)


def about(recording, poses, target, joints, order):
    """``(height of the place in metres, entries)`` for a hand, or None if no grasp is near."""
    arm = place_error.ARM
    at = place_error.look(recording.pile.part_bytes, recording.static_boxes, poses, target, joints, order)
    if at is None:
        return None
    cloud = planner.Scene(recording.pile.part_bytes, np.asarray(poses, float), recording.static_boxes).clouds[target]
    hand = arm.site(np.asarray(joints, float))
    place = float(hand[2] - at['high'] / 1e3)
    return place, dict(hand=at['high'], order=at['told']['high'], level=float(np.hypot(at['along'], at['across'])), turn=at['turn'], jaw=at['jaw'], meets=at['meets'], piece_mm=float(np.ptp(cloud[:, 2]) * 1e3), lifted_mm=float((cloud[:, 2].min() - planner.TABLE_Z) * 1e3), place_mm=(place - planner.TABLE_Z) * 1e3,
                       top_mm=float((cloud[:, 2].max() - place) * 1e3))


def attempt(row):
    arm, recording = place_error.ARM, load_trajectory(place_error.DATA / 'trajectories' / row['recording'])
    with np.load(row['motion'], allow_pickle=False) as file, np.load(row['plans'], allow_pickle=False) as plans:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        time, poses, starts, ways = file['time_s'], file['body_poses_xyz_wxyz'].astype(float), plans['time_s'], plans['plan_rad'].astype(float)
    told, joints, target = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), recording.command['target_index']
    first = round(float(starts[0]) / DT)
    shuts = np.flatnonzero(told[first:, 5] < continuation.SHUT)
    out = dict(group=row['group'], name=row['name'], pile=row['recording'].split('/')[0], kind=row['start_kind'], success=bool(row['success']), start=json.dumps([row['recording'], row['start_kind'], row['late']], sort_keys=True))
    if not len(shuts):
        return out
    tick = first + int(shuts[0])
    k = int(np.argmin(np.abs(time - tick * DT)))
    found = about(recording, poses[k], target, joints[tick], told[tick - 1])
    if found is None:
        return out
    place, entries = found
    out.update(entries, tick=tick)
    height = lambda q: float((arm.site(q)[2] - place) * 1e3)
    out['aims'] = []
    for n in [n for n in range(len(starts)) if round(float(starts[n]) / DT) <= tick][-6:]:
        plan, at = ways[n], round(float(starts[n]) / DT)
        heights, row_ = [height(q) for q in plan], continuation.shut(plan)
        out['aims'].append(dict(before_s=(tick - at) * DT, shut=None if row_ is None else heights[row_], shut_s=None if row_ is None else row_ / 30, low=min(heights), half=heights[15], now=heights[0], hand=height(joints[at])))
    start = PreparedStart(arm, recording, row['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    trial = Slot().begin(start)
    out['off'] = advance(trial, motion, tick)
    touching = {}
    for link, body, *_ in trial.demo.recorder.world.current_arm_contacts():
        what = 'table' if body == 0 else 'piece' if body - 1 == target else 'others'
        touching.setdefault(what, set()).add(str(link))
    out['touching'] = {key: sorted(value) for key, value in touching.items()}
    return out


def ordinary(row):
    recording = load_trajectory(Path(row['folder']))
    tick = closing(recording['tick_phase'])
    k = int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
    found = about(recording, recording['body_poses_xyz_wxyz'][k], recording.doc['command']['target_index'], recording['tick_joint_positions_rad'][tick], recording['requested_joint_targets_rad'][tick - 1])
    return dict(group='ordinary recordings', name=Path(row['folder']).name, pile=recording.doc['pile_id'], **(found[1] if found else {}))


def one(job):
    try:
        return (attempt if 'motion' in job else ordinary)(job)
    except Exception:
        return dict(group=job['group'], error=traceback.format_exc()[-400:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--attempts', type=Path, nargs='*', default=[])
    parser.add_argument('--ordinary', type=int, default=300)
    parser.add_argument('--processes', type=int, default=7)
    args = parser.parse_args()
    held, paths = set(reserved_piles(args.data)[0]) | set(evaluation_piles(args.data)), []
    for path in sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
        if path.parent.parent.name not in held and (doc := json.loads(path.read_bytes()))['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == ROBOT[6:70]:
            paths.append(str(path.parent))
    jobs = [dict(group='ordinary recordings', folder=paths[k]) for k in np.random.default_rng(5).permutation(len(paths))[:args.ordinary]]
    jobs += [dict(row, group=folder.name) for folder in args.attempts for row in read_attempts(folder)]
    print(len(jobs), 'jobs', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, begin, (args.data,), maxtasksperchild=30) as pool:
        rows = []
        for row in pool.imap_unordered(one, jobs):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    args.out.write_text(json.dumps(rows))
    print(len(rows), 'rows;', sum('error' in row for row in rows), 'errors', next((row['error'] for row in rows if 'error' in row), ''))


if __name__ == '__main__':
    main()
