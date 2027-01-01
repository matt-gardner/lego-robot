"""Does the planner go on as an ordinary grasp recording does, from the same state? usage: against_recordings.py DATA OUT [--each 50] [--processes 5] [--seed 41]

One state of each recording, a training pile each, drawn evenly over bands of the hand's distance from where its jaws close.
Three answers to every state, by the planner, for the same piece:

now     as corrections are made today (grasp_continuation.Early), of like grasps the one nearest to the hand
told    the same, but nearest to the grasp that the recording takes
older   as in the sets before 26 December (Continuation), nearest to the hand

OUT/NAME.json has the way each took; OUT/NAME.npz the orders for 50 camera frames (what a policy learns), recording first,
and the joints. ``against_recordings_table.py`` compares them. Finished states are not repeated.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import PATIENT_S, ROWS, Moment, at_frames  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from other_targets import allowed, ask, evaluation_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory

BANDS = (0, 5, 20, 50, 100, 200, 1000)  # Millimetres from the hand's place at closing.
ANSWERS = dict(now=(continuation.Early, False), told=(continuation.Early, True), older=(continuation.Continuation, False))


def closing(phases):
    found = np.flatnonzero(np.asarray(phases) == 'close')
    return int(found[0]) if len(found) else None


def study(args, arm, job):
    recording = load_trajectory(args.data / 'trajectories' / job['recording'])
    if not allowed(args.data, recording.doc, False):
        raise ValueError('not a training pile')
    phases, joints, orders = recording['tick_phase'], recording['tick_joint_positions_rad'].astype(float), recording['requested_joint_targets_rad'].astype(float)
    close, begins = closing(phases), int(np.flatnonzero(phases == 'approach')[0])
    grasp = arm.site(joints[close])
    ticks = [int(t) for t in recording.observation_ticks if begins + 50 <= t < close]
    away = np.array([np.linalg.norm(arm.site(joints[t])[:3] - grasp[:3]) for t in ticks]) * 1e3
    fits = np.flatnonzero((away >= BANDS[job['band']]) & (away < BANDS[job['band'] + 1]))
    if not len(fits):
        return dict(job, none='the recording has no such moment')
    tick = ticks[int(np.random.default_rng(job['seed']).choice(fits))]
    late = dict(phase='approach', offset_s=(tick - begins) * DT, occurrence=0)
    start = PreparedStart(arm, recording, late, build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    if start.late['tick'] != tick:
        raise RuntimeError('begins at another tick')
    trial = Slot().begin(start)
    recorder, target = trial.demo.recorder, trial.demo.target
    pressed, hand = continuation.both_jaws_press(recorder), arm.site(recorder.q[-1])
    moment, slot = Moment(trial), Slot()
    probe = continuation.Continuation(slot.begin(moment), hand)
    row = dict(job, tick=tick, away_mm=float(np.linalg.norm(hand[:3] - grasp[:3]) * 1e3), closes_s=(close - tick) * DT, grasp=grasp.tolist(), hand=hand.tolist(), stands=probe.stands, touches=len(probe.touches),
               low=continuation.low_beside(hand, probe.demo.points()), phase=str(phases[tick]), off_rad=float(np.abs(np.asarray(recorder.q[-1]) - joints[tick]).max()), answers={})
    kept = dict(recording=at_frames(orders, tick, ROWS), recording_joints=at_frames(joints, tick, ROWS), before=np.asarray(recorder.applied[-1], float))
    for name, (make, told) in ANSWERS.items():
        tries, going = ask(arm, slot, moment, target, target, grasp if told else hand, 2, pressed, False, make)
        last = tries[-1]
        found = dict(success=last['success'], kind=last['kind'], why=last['why'], tries=len(tries))
        if last['success']:
            done = going.recorder
            shuts = closing(np.asarray(done.tick_phase)[tick:])
            found.update(closes_s=shuts * DT, grasp=arm.site(done.q[tick + shuts]).tolist(), planned=last.get('grasp'))
            kept[name], kept[name + '_joints'] = at_frames(done.requested, tick, ROWS), at_frames(done.q, tick, ROWS)
        row['answers'][name] = found
    np.savez_compressed(args.out / f"{job['name']}.npz", **kept)
    return row


def check(job):
    args, job = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        row = study(args, planner.Arm(str(args.data / 'robot' / ROBOT)), job)
        path = args.out / f"{job['name']}.json"
        path.with_suffix('.partial').write_text(json.dumps(row))
        path.with_suffix('.partial').rename(path)
        return job['name'], row.get('none') or f"{row['away_mm']:.0f} mm {[found['kind'] if found['success'] else found['why'] for found in row['answers'].values()]}"
    except Exception as error:
        (args.out / f"{job['name']}.failed").write_text(traceback.format_exc())
        return job['name'], f'{type(error).__name__}: {error}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--each', type=int, default=50, help='states in each band')
    parser.add_argument('--processes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=41)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    held = set(reserved_piles(args.data)[0]) | set(evaluation_piles(args.data))
    folders, rng, jobs = sorted(path for path in (args.data / 'trajectories').glob('pile_*') if path.name not in held), np.random.default_rng(args.seed), []
    for i in rng.permutation(len(folders)):
        paths = [path.parent for path in sorted(folders[i].glob('traj_*/trajectory.json')) if (doc := json.loads(path.read_bytes()))['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion']
                 and doc['robot_sha256'] == ROBOT[6:70] and 'engine' in doc and doc['source'] == 'scripts/collect_trajectories.py']
        if not paths:
            continue
        path = paths[int(rng.integers(len(paths)))]
        jobs.append(dict(name=f'{path.parent.name}-{path.name[5:13]}', recording=f'{path.parent.name}/{path.name}', band=len(jobs) % (len(BANDS) - 1), seed=int(rng.integers(2 ** 31))))
        if len(jobs) == args.each * (len(BANDS) - 1):
            break
    todo = [(args, job) for job in jobs if not any((args.out / f"{job['name']}{end}").exists() for end in ('.json', '.failed'))]
    print(len(jobs), 'states,', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=10) as pool:
        for name, line in pool.imap_unordered(check, todo):
            print(name, line, flush=True)


if __name__ == '__main__':
    main()
