"""Can the scripted planner finish a grasp from where a policy's failed attempt stood?

usage: planner_takeover.py DATA ATTEMPTS.json OUT.jsonl [--processes 6] [--tries 2]

ATTEMPTS.json lists ``dict(name, recording, late, motion)``: ``recording`` and ``late`` as the attempt's start was
prepared, ``motion`` the npz an episode server wrote with ``keep_motion``. The attempt is run again up to a moment,
which must give the same joints as then. The jaws let go and the hand backs up; then the planner plans one grasp from
the pieces as they lie and carries it out. The recorder's own check of a grasp judges it.

Moments: ``start``; ``before``, half a second before the jaws first begin to close; ``after``, the end of the attempt.
Nothing here is for training. DATA is only read.
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
import traceback

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory

BEFORE_S = .5
CLOSING = .25  # Of the way from the jaws' widest to their narrowest target in the attempt.
LEAST_CLOSING = .2  # Radians. An attempt whose jaws move less than this never closed.
LET_GO = .2  # Radians to open before backing up.
BACK_UP = (.05, .04, .03, .02)  # Metres straight up before going to the new grasp.


def moments(requested, first):
    """Ticks to take over at, by name. ``requested`` holds the attempt's targets per tick, ``first`` its first own tick."""
    jaw, last = np.asarray(requested)[first:, 5], len(requested)
    found = dict(start=first, after=last)
    if len(jaw) and jaw.max() - jaw.min() >= LEAST_CLOSING:
        widest = np.maximum.accumulate(jaw)
        closing = np.flatnonzero(widest - jaw >= CLOSING * (jaw.max() - jaw.min()))
        if len(closing):
            found['before'] = max(first, first + int(closing[0]) - round(BEFORE_S / DT))
    return found


def replay(trial, motion, tick):
    """Repeat the attempt's own targets up to ``tick``. Returns the largest difference of a joint, which should be 0."""
    recorder, worst = trial.demo.recorder, 0.
    for now in range(len(recorder.requested), tick):
        trial._tick(motion['requested_joint_targets_rad'][now])
    worst = float(np.abs(np.asarray(recorder.q[-1]) - motion['tick_joint_positions_rad'][len(recorder.requested)]).max())
    return worst


def take_over(trial, arm, seed):
    """Plan from the pieces as they lie now, back up and grasp. Returns the verdict."""
    demo, recorder = trial.demo, trial.demo.recorder
    recorder.phase = 'approach'
    seen, joints = len(recorder.observations), np.asarray(demo.world.joints(), float)
    site = arm.site(joints)
    recorder.request = joints.copy()
    recorder.move([np.r_[joints[:5], min(joints[5] + LET_GO, arm.opened)]], .4)  # Lets go of whatever is between the jaws.
    raised = next((q for d in BACK_UP if (q := raise_hand(arm, joints, site, d)) is not None), None)
    if raised is not None:
        recorder.move([np.r_[raised, recorder.request[5]]], .8)
    recorder.hold(.5)
    now = np.asarray(demo.world.poses(), float)  # Backing up may have moved pieces, so plan only now.
    demo.scene = planner.Scene(demo.scene.parts, now, demo.scene.walls)
    demo.start, recorder.start = now[demo.target].copy(), now
    recorder.new_hold()
    try:
        plan = demo.plan = planner.plan_grasp(arm, demo.scene, demo.target, np.random.default_rng(seed))
    except planner.NoPlan as error:
        return dict(success=False, why=f'no plan: {error}', raised=raised is not None)
    middle, heading, pitch = plan['above'], plan['heading'], plan['pitch']
    try:
        success, report = demo.grasp()
    except demo_recorder.Failed as error:
        return dict(success=False, why=str(error), raised=raised is not None)
    _, _, _, links, bodies = zip(*recorder.observations[seen:])
    overlap = float(arm.camera.overlap([row[4] for row in links], bodies, demo.scene.parts) * 1e3)
    why = None if success else 'not held'
    if success and overlap > demo_recorder.CAMERA_OVERLAP_MM:
        success, why = False, 'camera passed through a piece'
    return dict(success=bool(success), why=why, raised=raised is not None, camera_overlap_mm=overlap, **{key: float(value) for key, value in report.items()},
                heading=float(heading), pitch=float(pitch), above=np.asarray(middle).tolist())


def raise_hand(arm, joints, site, height):
    """Arm joints with the hand ``height`` higher, keeping its attitude as well as five joints allow, or None."""
    goal, q = np.asarray(site[:3], float) + [0., 0., height], np.asarray(joints, float).copy()
    for _ in range(60):
        here = np.asarray(arm.site(q)[:3], float)
        if np.linalg.norm(goal - here) < 5e-4:
            return q[:5] if np.abs(q[:5] - joints[:5]).max() < 1. else None
        slope = np.empty((3, 3))
        for column, joint in enumerate((1, 2, 3)):
            moved = q.copy()
            moved[joint] += 1e-4
            slope[:, column] = (np.asarray(arm.site(moved)[:3], float) - here) / 1e-4
        q[1:4] += np.clip(np.linalg.pinv(slope, rcond=1e-2) @ (goal - here), -.1, .1)
    return None


def check(job):
    args, attempt = job
    rows = []
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = 600.
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        trajectory = load_trajectory(args.data / 'trajectories' / attempt['recording'])
        start = PreparedStart(arm, trajectory, attempt['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
        with np.load(attempt['motion'], allow_pickle=False) as file:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        for moment, tick in moments(motion['requested_joint_targets_rad'], start.late['tick']).items():
            for seed in range(args.tries):
                trial = Slot().begin(start)
                off = replay(trial, motion, tick)
                row = dict(name=attempt['name'], moment=moment, seed=seed, tick=tick, time_s=(tick - start.late['tick']) * DT, replay_error_rad=off)
                row.update(take_over(trial, arm, seed))
                rows.append(row)
                if row['success'] or str(row['why']).startswith('no plan'):
                    break
    except Exception as error:
        rows.append(dict(name=attempt['name'], error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-1500:]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=6)
    parser.add_argument('--tries', type=int, default=2)
    args = parser.parse_args()
    jobs = [(args, attempt) for attempt in json.loads(args.attempts.read_text())]
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool, args.out.open('w') as out:
        for rows in pool.imap_unordered(check, jobs):
            for row in rows:
                out.write(json.dumps(row) + '\n')
            out.flush()
            print(rows[0]['name'], [(row.get('moment'), row.get('success'), row.get('why') or row.get('error')) for row in rows], flush=True)


if __name__ == '__main__':
    sys.exit(main())
