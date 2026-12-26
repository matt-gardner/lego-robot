"""States around a closing that went wrong or right, and what to do then. usage: miss_states.py DATA OUT [--attempts FOLDER ...] [--piles 350] [--again 1] [--processes 8] [--seed 61] [--evaluation]

``correction.closing.state`` says which:
open beside   the jaws are open and the hand is not in a good place yet: correct, then close
in place      the jaws are open and the hand is in a good place: close
shut beside   the jaws have closed and do not hold the piece: open, move as little as needed, close
holds         both jaws press on the piece and it has not been lifted: lift

From attempts of a policy: moments in the last 2 s before its jaws are first told to shut, and from 0.6 s after that on. From recordings, for ``--piles`` piles: one place 8 to 30 mm beside or above the recorded one from which closing misses, up to
10 degrees turned, as "open beside" and closed there, and the recorded place open and closed; the four share ``closing.twin``, that is everything up to 0.7 s before closing.
OUT gets ``all/trajectories`` like other corrections and ``states/NAME.json``. Finished ones are not repeated.
"""
import argparse
from collections import Counter
import json
import math
import multiprocessing
from pathlib import Path
import traceback
import zlib

from planner_takeover import PATIENT_S, ROWS, Moment, advance, at_frames, keep_correction, read_attempts  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from other_targets import allowed, ask, evaluation_piles, judged
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.correction_selection import choose
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.policy_trial import next_frame_tick, start_tick
from so101.trajectory_data import load_trajectory
from turned_near_piece import closing_way

GOOD = .004, .004, math.radians(10)  # Level, height, turn of a hand in a good place.
NEAR = .040


def off_grasp(arm, trial):
    """Level and height in metres and turn in radians from the nearest fitting grasp, or None."""
    demo, joints = trial.demo, np.asarray(trial.demo.recorder.q[-1], float)
    scene, hand = planner.Scene(demo.scene.parts, np.asarray(demo.world.poses(), float), demo.scene.walls), arm.site(joints)
    obstacles = continuation.Obstacles(scene, demo.target)
    for option in continuation.nearest_grasps(arm, scene, demo.target, hand, joints):
        if option[0] > .12:
            return None
        grasp = continuation.fit(arm, obstacles, option, joints)
        if grasp is not None:
            away = hand[:3] - grasp['site']
            turn = (closing_way(planner.rotation(hand[3:])) - closing_way(option[2]) + math.pi / 2) % math.pi - math.pi / 2
            return None if np.linalg.norm(away) > NEAR else (float(np.linalg.norm(away[:2])), float(away[2]), turn)
    return None


def answer(args, arm, trial, trajectory, job, name, policy, first, about):
    recorder, target, tick = trial.demo.recorder, trial.demo.target, len(trial.demo.recorder.requested)
    shut, pressed = bool(recorder.request[5] < continuation.SHUT), continuation.both_jaws_press(recorder)
    risen = float(trial.demo.pose[2] - trial.demo.start[2])
    off = off_grasp(arm, trial)
    row = dict(about, name=name, tick=tick, shut=shut, risen_mm=risen * 1e3)
    if risen > .003:
        return dict(row, result='the piece is lifted already')
    if off is None:
        return dict(row, result='not near a fitting grasp')
    row.update(level_mm=off[0] * 1e3, high_mm=off[1] * 1e3, turn_deg=math.degrees(off[2]))
    good = off[0] < GOOD[0] and abs(off[1]) < GOOD[1] and abs(off[2]) < GOOD[2]
    if not shut and recorder.request[5] < np.asarray(recorder.requested[-60:], float)[:, 5].max() - .05:
        return dict(row, result='the jaws are just closing')
    state = 'holds' if shut and pressed else 'shut beside' if shut else 'in place' if good else 'open beside'
    if not shut and pressed:
        return dict(row, result='pressed with open jaws')
    moment, slot = Moment(trial), Slot()
    tries, going = ask(arm, slot, moment, target, target, arm.site(recorder.q[-1]), 2, pressed, state == 'holds', continuation.Early)
    last = tries[-1]
    if state in ('open beside', 'in place'):  # What the answer does decides, not my limits.
        state = 'in place' if last['kind'] == 'carry on' else 'open beside'
    row.update(state=state, kind=last['kind'], tries=len(tries), good=good)
    if not last['success']:
        return dict(row, result='planner fails: ' + str(last['why'])[:60])
    if state == 'holds' and last['kind'] != 'carry on':
        return dict(row, result='held, but does not hold when lifted')
    if state == 'shut beside' and last['kind'] == 'carry on':
        return dict(row, result='lifts although it did not seem to hold')
    facts, = judged(dict(name=name, decision=2, tick=tick, time_s=0., target=target, success=True, kind=last['kind'], why=None, tries=tries, stage='before contact', moved_mm=0.), going, arm)
    chosen, left = choose([facts])
    if not chosen:
        return dict(row, result='left out: ' + next(why for why, n in left.items() if n))
    told = np.asarray(going.recorder.requested[tick:], float)[:, 5]
    after = going.recorder.tick_phase[tick:]
    closes = next((k for k, phase in enumerate(after) if phase == 'close'), None)
    row.update(moment=facts['moment'], rise_mm=facts['rise'] * 1e3, closes_s=None if closes is None else closes * DT, opens_s=next((k * DT for k, jaw in enumerate(told) if jaw > .02), None) if state == 'shut beside' else None)
    more = dict(moment=facts['moment'], state_repeats=True, policy_plan_rad=None, source_state='attempt' if job.get('motion') else 'recording', made=f"closing: {state}",
                closing=dict(state=state, twin=about.get('twin'), level_mm=row['level_mm'], high_mm=row['high_mm'], turn_deg=row['turn_deg'], shut_for_s=about.get('shut_for_s')))
    if args.evaluation:
        more['use'] = 'evaluation only'
    saved = keep_correction(args, dict(name=name, recording=job['recording'], late=about['late'], weights=job.get('weights'), motion=job.get('motion')), trajectory, dict(decision=0, tick=tick, tries=tries, kind=last['kind']), going, policy, first, None, more)
    return dict(row, result='works', saved=saved)


def begin(args, arm, recording, late):
    trajectory = load_trajectory(args.data / 'trajectories' / recording)
    if not allowed(args.data, trajectory.doc, args.evaluation):
        raise ValueError('not a validation pile' if args.evaluation else 'not a training pile')
    start = PreparedStart(arm, trajectory, late, build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    return trajectory, start.late['tick'], Slot().begin(start)


def from_attempt(args, arm, job):
    rng, rows = np.random.default_rng(zlib.crc32(job['name'].encode())), []
    trajectory, first, trial = begin(args, arm, job['recording'], job['late'])
    with np.load(job['motion'], allow_pickle=False) as file:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
    told = motion['requested_joint_targets_rad']
    shuts = np.flatnonzero((told[first:, 5] < continuation.SHUT))
    shuts = first + int(shuts[0]) if len(shuts) else None
    frames = np.array([t for t in (next_frame_tick(k) for k in range(1, 2000)) if first < t < len(told) - 1])
    end = len(told) if shuts is None else shuts
    before = frames[(frames > end - 1000) & (frames < end - 25)]
    after = frames[frames > end + 300] if shuts is not None else frames[:0]
    if job['success']:
        after = after[after < end + 800]
    picks = []
    for pool, count in ((before, 1 if job['success'] else 2), (after, 1 if job['success'] else 3)):  # Spread out over the time there is.
        parts = np.array_split(pool, count) if len(pool) >= count else []
        picks += [int(rng.choice(part)) for part in parts]
    for tick in sorted(picks):
        if advance(trial, motion, tick) > 1e-6:
            raise RuntimeError('the attempt does not repeat')
        about = dict(late=job['late'], shut_for_s=None if shuts is None or tick < shuts else (tick - shuts) * DT)
        rows.append(answer(args, arm, trial, trajectory, job, f"{job['name']}-c{tick}", at_frames(told, tick, ROWS), first, about))
    return rows


def close_here(trial):
    recorder = trial.demo.recorder
    begin_, end = recorder.request.copy(), np.r_[recorder.request[:5], planner.CLOSED]
    for k in range(1, 501):
        u = k / 500
        trial._tick(begin_ + (end - begin_) * u ** 3 * (10 - 15 * u + 6 * u * u))


def wait(trial, frames):
    recorder = trial.demo.recorder
    frame = math.ceil(len(recorder.requested) * DT * 30) + frames
    while next_frame_tick(frame) < len(recorder.requested):
        frame += 1
    while len(recorder.requested) < next_frame_tick(frame):
        trial._tick(recorder.request)


def made(args, arm, job):
    rng, rows = np.random.default_rng(zlib.crc32(job['name'].encode())), []
    recording = load_trajectory(args.data / 'trajectories' / job['recording'])
    moment = -float(rng.uniform(.02, .2))
    joints = recording['requested_joint_targets_rad'][start_tick(recording, 'close', moment) - 1].astype(float)
    offset, stood = None, int(rng.integers(12, 36))  # Open hands stand as long beside the place as in it, and long enough that the pictures before do not show how they got there.
    for number in range(5):  # A place from which closing misses; a wider one each time the jaws still catch the piece.
        wide, way = 1 + .35 * number, rng.uniform(0, 2 * math.pi)
        far, up = (rng.uniform(.008, .016), rng.uniform(0, .006)) if rng.random() < .5 else (rng.uniform(0, .008), rng.uniform(.006, .015))
        moved = continuation.move_hand(arm, joints, (math.cos(way) * far * wide, math.sin(way) * far * wide, up * wide))
        if moved is None:
            continue
        shift = np.r_[moved - joints[:5], 0.]
        shift[4] += rng.uniform(-1, 1) * math.radians(10)
        trial = begin(args, arm, job['recording'], dict(phase='close', offset_s=moment, occurrence=0, joint_offset=shift.tolist()))[2]
        close_here(trial)
        if not continuation.both_jaws_press(trial.demo.recorder):
            offset = shift
            break
    for state, shift, shuts in (('open', offset, False), ('shut', offset, True), ('ready', np.zeros(6), False), ('hold', np.zeros(6), True)):
        if shift is None:
            continue
        late = dict(phase='close', offset_s=moment, occurrence=0, joint_offset=shift.tolist())
        trajectory, first, trial = begin(args, arm, job['recording'], late)
        if shuts:
            close_here(trial)
        frames = stood if not shuts else int(rng.integers(6, 60 if state == 'shut' else 20))
        wait(trial, frames)
        rows.append(answer(args, arm, trial, trajectory, job, f"{job['name']}-{state}", np.tile(trial.demo.recorder.request, (ROWS, 1)), first, dict(late=late, twin=job['name'], shut_for_s=(frames / 30 + 1.) if shuts else None)))
    return rows


def check(job):
    args, job = job
    path = args.out / 'states' / f"{job['name']}.json"
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        rows = (from_attempt if job.get('motion') else made)(args, planner.Arm(str(args.data / 'robot' / ROBOT)), job)
    except Exception as error:
        rows = [dict(result=f'{type(error).__name__}: {error}'[:160], trace=traceback.format_exc())]
    path.with_suffix('.partial').write_text(json.dumps(dict(job, rows=rows), default=float))
    path.with_suffix('.partial').rename(path)
    return job['name'], [f"{row.get('state', '-')}: {row['result']}" for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--attempts', type=Path, nargs='*', default=[])
    parser.add_argument('--piles', type=int, default=350)
    parser.add_argument('--again', type=int, default=1, help='places beside each recorded one')
    parser.add_argument('--each', type=int, default=1, help='recordings from one pile')
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=61)
    parser.add_argument('--evaluation', action='store_true')
    args = parser.parse_args()
    if args.evaluation and args.attempts:
        parser.error('no attempts for evaluation')
    args.corrections = args.out / 'all'
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    held, present = set(reserved_piles(args.data)[0]), evaluation_piles(args.data)
    jobs = [dict(name=row['name'], recording=row['recording'], late=row['late'], motion=row['motion'], success=bool(row['success']), weights=row['weights']) for folder in args.attempts for row in read_attempts(folder)]
    rng, folders, piles = np.random.default_rng(args.seed), sorted(path for path in (args.data / 'trajectories').glob('pile_*') if (path.name in present if args.evaluation else path.name not in held | set(present))), 0
    for i in rng.permutation(len(folders)):
        paths = [path.parent for path in sorted(folders[i].glob('traj_*/trajectory.json')) if (doc := json.loads(path.read_bytes()))['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == ROBOT[6:70] and 'engine' in doc]
        if not paths or piles == args.piles:
            continue
        piles += 1
        for k in rng.permutation(len(paths))[:args.each]:
            jobs += [dict(name=f'{paths[k].parent.name}-{paths[k].name[5:13]}-miss{args.seed}-{n}', recording=f'{paths[k].parent.name}/{paths[k].name}') for n in range(args.again)]
    todo = [(args, job) for job in jobs if not (args.out / 'states' / f"{job['name']}.json").exists()]
    print(len(jobs), 'jobs on', piles, 'piles and', sum('motion' in job for job in jobs), 'attempts;', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=6) as pool:
        for name, words in pool.imap_unordered(check, todo):
            print(name, words, flush=True)
    rows = [row for path in (args.out / 'states').glob('*.json') for row in json.loads(path.read_text())['rows']]
    print(Counter((row.get('state'), row['result'] == 'works') for row in rows), Counter(row['result'][:60] for row in rows).most_common(12))


if __name__ == '__main__':
    main()
