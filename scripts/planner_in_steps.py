"""Does the planner finish a grasp if it is asked anew every half second, as a policy is?

usage: planner_in_steps.py DATA CASES.json OUT [--processes 5] [--remember]
       planner_in_steps.py DATA CASES.json --choose SET... [--each 8] [--pieces 40]

A policy carries out 15 of its 50 targets and then plans again from what it sees. If the planner's answers are good examples,
the planner itself must get there that way: from every state on the way the answer has to go on, not begin again.

Each case is a published correction and a tick in it. From there the grasp is done twice, judged by the same check: with the
recording's own targets in one go, and in steps. In steps the planner knows only the state: the pieces, the joints, the
orders so far. With ``--remember`` it also knows where its last answer was heading and whether that was about to close.
OUT gets ``NAME.json`` with one row a step. Nothing is saved as a recording. ``--choose`` writes CASES.json: states from rest,
on the way, beside the piece and with only closing missing, and the same grasps while they close and while they lift.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import time
import traceback

from planner_takeover import EVERY, PATIENT_S, ROWS, Moment, advance, at_frames  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from other_targets import allowed, ask, evaluation_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.other_targets import retarget
from so101.policy_trial import LIFTED, next_frame_tick
from so101.trajectory_data import load_trajectory

SLOWER, SPARE_S = 3., 5.  # Steps may take so many times as long as one go, and so much longer, before it counts as never finishing.
CLOSING_S, LIFTING_S = (.2, 1.1), (.1, 1.2)  # Where in those phases a case begins.


def frame_tick(tick):
    """The first camera frame's tick at or after ``tick``."""
    return next(t for k in range(10 ** 5) if (t := next_frame_tick(k)) >= tick)


def choose(args, arm):
    """``--each`` cases of every stage, each from another pile where there are enough."""
    rng, found, used = np.random.default_rng(args.seed), [], set()
    paths = [path for folder in args.choose for path in sorted(folder.glob('trajectories/*/traj_*/trajectory.json'))]
    counts = dict.fromkeys(('from rest', 'on the way', 'beside', 'close now', 'closing', 'lifting'), 0)
    for i in rng.permutation(len(paths)):
        doc = json.loads(paths[i].read_text())
        if doc['pile_id'] in used:
            continue
        with np.load(paths[i].parent / 'motion.npz') as file:
            q, phase, bodies = file['tick_joint_positions_rad'], file['tick_phase'], file['body_poses_xyz_wxyz']
        tick = doc['correction']['decision_tick']
        closes = [t for t in np.flatnonzero(phase == 'close') if t >= tick]
        lifts = [t for t in np.flatnonzero(phase == 'lift') if t >= tick]
        if bodies.shape[1] > args.pieces or not closes or not lifts:
            continue
        hand, grasp = arm.site(q[tick]), arm.site(q[closes[0]])
        speed, far = np.linalg.norm(hand[:3] - arm.site(q[tick - 25])[:3]) / .05, np.linalg.norm(hand[:3] - grasp[:3])
        stage = 'close now' if doc['correction']['kind'] == 'carry on' else 'beside' if .005 <= far <= .025 and speed < .02 else 'from rest' if far > .06 and speed < .02 else 'on the way' if far > .025 and speed > .04 else None
        options = [(name, at) for name, at in ((stage, tick), ('closing', closes[0] + rng.uniform(*CLOSING_S) / DT), ('lifting', lifts[0] + rng.uniform(*LIFTING_S) / DT)) if name and counts[name] < args.each]
        if not options:
            continue
        name, at = min(options, key=lambda row: counts[row[0]])
        counts[name] += 1
        used.add(doc['pile_id'])
        found.append(dict(name=f"{name.replace(' ', '-')}-{counts[name]}", stage=name, folder=str(paths[i].parent), tick=frame_tick(at)))
        if min(counts.values()) >= args.each:
            break
    print(counts)
    args.cases.write_text(json.dumps(found, indent=1))


def in_steps(arm, trial, own, limit_s, remember, make=continuation.Continuation):
    """Ask, carry out half a second, and so on. Returns one row a step."""
    recorder, target, rows, slot, plan, whole = trial.demo.recorder, trial.demo.target, [], Slot(), None, None
    began = len(recorder.requested)
    trial.last_tick, going_on = began + round(limit_s / DT), True
    while going_on:
        tick, before = len(recorder.requested), arm.site(recorder.q[-1])
        jaw, piece = float(recorder.q[-1][5]), np.array(trial.demo.pose[:3])
        pressed, closing, toward = continuation.both_jaws_press(recorder), bool(recorder.request[5] < planner.CLOSED + .02), before
        if remember and plan is not None:
            closing, toward = closing or continuation.shut(plan[:EVERY + 1]) is not None, continuation.aim(arm, plan)
        moment = Moment(trial)
        tries, going = ask(arm, slot, moment, target, own, toward, 2, pressed, closing, make)
        row = dict(time_s=(tick - began) * DT, kind=tries[-1]['kind'], works=tries[-1]['success'], why=tries[-1]['why'], tries=len(tries), failed=[(row['kind'], row['why']) for row in tries if not row['success']], pressed=pressed, order_closed=closing,
                   touches=len(continuation.arm_touches(recorder.world)), jaw_deg=float(np.degrees(jaw)))
        if row['works']:
            whole = at_frames(going.recorder.requested, tick)
            phases = np.asarray(going.recorder.tick_phase)[tick:]
            row.update(whole_s=len(phases) * DT, closes_in_s=float(np.argmax(phases == 'close') * DT) if (phases == 'close').any() else None,
                       lifts_in_s=float(np.argmax(phases == 'lift') * DT) if (phases == 'lift').any() else None)
        elif whole is None or len(rows) > 3 and not any(late['works'] for late in rows[-3:]):  # Else it goes on with what was planned; these moments are counted.
            rows.append(row)
            break
        ours = np.vstack([whole, np.repeat(whole[-1:], EVERY + 1, 0)])
        plan, whole = ours[EVERY:], whole[EVERY:] if len(whole) > EVERY else whole[-1:]
        going_on = trial.run(ours[:EVERY + 1])
        after = arm.site(recorder.q[-1])
        row.update(moved_mm=float(np.linalg.norm(after[:3] - before[:3]) * 1e3), turned_deg=float(np.degrees(continuation.turn_between(after[3:], before[3:]))),
                   jaw_moved_deg=float(np.degrees(recorder.q[-1][5] - jaw)), piece_rose_mm=float((trial.demo.pose[2] - piece[2]) * 1e3), window_open=trial.opened is not None, report={key: float(value) for key, value in trial.report.items()},
                   slip_mm=None if trial.before is None else float(np.linalg.norm(trial.demo.in_hand() - trial.before) * 1e3))
        rows.append(row)
    return rows


def lifted_after(trial, tick):
    """Seconds from ``tick`` until the piece is ``LIFTED`` up for good, or None. The verdict itself may come later: it starts its 1.4 s again whenever a jaw's contact flickers."""
    recorder, start = trial.demo.recorder, trial.demo.start[2]
    low = [row[0] for row in recorder.observations if row[4][trial.demo.target][2] - start < LIFTED]
    done = max(low, default=0.) - tick * DT
    return max(0., done) if recorder.observations[-1][0] - tick * DT > done + .01 else None


def study(args, arm, case):
    folder = Path(case['folder'])
    doc = json.loads((folder / 'trajectory.json').read_text())
    correction, target = doc['correction'], doc['command']['target_index']
    trajectory = load_trajectory(args.data / 'trajectories' / correction['recording'])
    if not allowed(args.data, trajectory.doc, args.evaluation):
        raise ValueError('not a pile of the kind asked for')
    if trajectory.command['phrase'] != 'grasp':
        trajectory.command = dict(phrase='grasp', target_index=trajectory.command['target_index'], goal_xy=None)
    start = PreparedStart(arm, trajectory, correction['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    with np.load(folder / 'motion.npz') as file:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
    result = dict(case, pieces=len(trajectory['body_poses_xyz_wxyz'][0]), kind=correction['kind'])

    def stand():
        trial = Slot().begin(start)
        if target != trial.demo.target:
            retarget(trial, target)
        if advance(trial, motion, case['tick']):
            raise RuntimeError('the recording does not repeat')
        return trial

    trial = stand()
    trial.last_tick = 10 ** 9
    told = at_frames(motion['requested_joint_targets_rad'], case['tick'])
    trial.run(np.vstack([told, np.repeat(told[-1:], 45, 0)]))
    one_go = (len(trial.demo.recorder.requested) - case['tick']) * DT
    result.update(one_go=dict(success=bool(trial.success), seconds=one_go, lifted_s=lifted_after(trial, case['tick'])))
    trial = stand()
    rows = in_steps(arm, trial, target, SLOWER * one_go + SPARE_S, args.remember, continuation.Early if args.early else continuation.Continuation)
    if args.keep_motion:
        done = trial.demo.recorder
        np.savez_compressed(args.out / f"{case['name']}.npz", requested_joint_targets_rad=np.asarray(done.requested), tick_joint_positions_rad=np.asarray(done.q))
    result.update(steps=rows, in_steps=dict(success=bool(trial.success), lifted_s=lifted_after(trial, case['tick']), seconds=(len(trial.demo.recorder.requested) - case['tick']) * DT, why=trial.failure or (None if trial.success else rows[-1]['why'])))
    return result


def check(job):
    args, case = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        clock = time.time()
        result = study(args, planner.Arm(str(args.data / 'robot' / ROBOT)), case)
        (args.out / f"{case['name']}.json").write_text(json.dumps(dict(result, wall_s=time.time() - clock)))
        a, b = result['one_go'], result['in_steps']
        return f"{case['name']}: one go {a['success']}, up after {a['lifted_s'] or 0:.1f} s; in steps {b['success']}, up after {b['lifted_s'] or 0:.1f} s {b['why'] or ''}"
    except Exception:
        return f"{case['name']}: {traceback.format_exc()[-1200:]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('cases', type=Path)
    parser.add_argument('out', type=Path, nargs='?')
    parser.add_argument('--choose', type=Path, nargs='+')
    parser.add_argument('--each', type=int, default=8)
    parser.add_argument('--pieces', type=int, default=40, help='only piles of at most so many')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--processes', type=int, default=5)
    parser.add_argument('--keep-motion', action='store_true', help='also save the orders and joints of the way in steps')
    parser.add_argument('--remember', action='store_true')
    parser.add_argument('--early', action='store_true', help='in steps, hands that still move get going at once too (grasp_continuation.Early)')
    parser.add_argument('--evaluation', action='store_true')
    args = parser.parse_args()
    if args.choose:
        demo_recorder.engine(wheels=args.data / 'engine')
        choose(args, planner.Arm(str(args.data / 'robot' / ROBOT)))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(args, case) for case in json.loads(args.cases.read_text()) if not (args.out / f"{case['name']}.json").exists()]
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        for line in pool.imap_unordered(check, jobs):
            print(line, flush=True)


if __name__ == '__main__':
    main()
