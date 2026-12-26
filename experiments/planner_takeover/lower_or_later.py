"""Would the policy's own plan hold the piece if it went a little lower, or closed only once it is down? usage: lower_or_later.py DATA OUT.json --attempts FOLDER ... [--processes 7]

Every attempt whose jaws were told to shut, failed or not, is repeated in the engine up to the second decision before that. From there the plan the policy had then is played to its end:
as it is     unchanged
2 mm, 4 mm   its arm targets that much lower, the shift growing over the first third of a second
later        the arm as planned with the jaws as they are now, and closing at the end
later 2 mm   both
then the planner holds and lifts, and the unchanged check decides. "As it is" is not the attempt itself: that took two more plans.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import PATIENT_S, TRY_S, Moment, advance, decisions, read_attempts  # First: sets thread counts before numpy.
import numpy as np

import place_error
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory

WAYS = {'as it is': (0., False), '2 mm': (.002, False), '4 mm': (.004, False), 'later': (0., True), 'later 2 mm': (.002, True)}


def begin(data):
    demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
    place_error.begin(data)


def changed(plan, down, later, jaw):
    plan = np.array(plan, float)
    if later:
        plan[:, 5] = jaw
        first = continuation.shut(plan)
        assert first is None
    if down:
        for k in range(len(plan)):
            low = continuation.move_hand(place_error.ARM, plan[k], (0., 0., -down))
            if low is not None:
                plan[k, :5] += (low - plan[k, :5]) * min(1., (k + 1) / 10)
    return plan


def study(row):
    arm, recording = place_error.ARM, load_trajectory(place_error.DATA / 'trajectories' / row['recording'])
    out = dict(group=row['group'], name=row['name'], pile=row['recording'].split('/')[0], kind=row['start_kind'], success=bool(row['success']), ways={})
    try:
        with np.load(row['motion'], allow_pickle=False) as file, np.load(row['plans'], allow_pickle=False) as plans:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
            taken = decisions(motion, {key: plans[key] for key in ('time_s', 'plan_rad')}, 0)
        told = motion['requested_joint_targets_rad'][:, 5]
        shuts = np.flatnonzero(told[taken[0][0]:] < continuation.SHUT)
        if not len(shuts):
            return out
        shut = taken[0][0] + int(shuts[0])
        before = [entry for entry in taken if entry[0] <= shut][-2:]
        tick, plan = before[0]
        out.update(before_s=(shut - tick) * DT, plans=len(before), closes=continuation.shut(plan) is not None)
        start = PreparedStart(arm, recording, row['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
        trial = Slot().begin(start)
        out['off'] = advance(trial, motion, tick)
        moment, slot = Moment(trial), Slot()
        for name, (down, later) in WAYS.items():
            run = slot.begin(moment)
            run.last_tick = 10 ** 9
            run.run(changed(np.clip(plan, run.limits[:, 0], run.limits[:, 1]), down, later, float(run.demo.recorder.request[5])))
            demo_recorder.ATTEMPT_LIMIT = TRY_S
            pressed = continuation.both_jaws_press(run.demo.recorder)
            going = continuation.Continuation(run, np.zeros(7), pressed)
            report = going.run('carry on')
            demo_recorder.ATTEMPT_LIMIT = PATIENT_S
            out['ways'][name] = dict(success=bool(report['success']), why=report['why'], pressed=pressed)
    except Exception:
        out['error'] = traceback.format_exc()[-500:]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--attempts', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=7)
    args = parser.parse_args()
    done = [json.loads(line) for line in args.out.with_suffix('.jsonl').read_text().splitlines()] if args.out.with_suffix('.jsonl').exists() else []
    known = {(row['group'], row['name']) for row in done}
    jobs = [dict(row, group=folder.name) for folder in args.attempts for row in read_attempts(folder)]
    jobs = sorted((job for job in jobs if (job['group'], job['name']) not in known), key=lambda job: 'whole' in job['start_kind'])  # Late ones first.
    print(len(jobs), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, begin, (args.data,), maxtasksperchild=20) as pool, args.out.with_suffix('.jsonl').open('a') as file:
        for row in pool.imap_unordered(study, jobs):
            file.write(json.dumps(row) + '\n')
            file.flush()


if __name__ == '__main__':
    main()
