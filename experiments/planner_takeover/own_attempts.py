"""Corrections of a policy's own failed grasps: over the piece, and just before the wrong closing.

usage: own_attempts.py run DATA OUT ATTEMPTS [--processes 6] [--limit FILE] [--first N]     goes on where it stopped; checks and files of continue_commands.py
       own_attempts.py moments DATA ATTEMPTS                                                only counts the moments, no simulation
       own_attempts.py table OUT

ATTEMPTS is a collection's folder (``attempts.jsonl``, ``motion``, ``decisions``). It may still grow: run again for the new ones. Only failed grasps on training piles.
Moments, each a decision of the policy:
hover          the last one with the hand still 25 mm or more over where it first closed, at least half a second before the next moment
closing        the last one before the jaws are first told to shut; if they never are, the last one where the hand stands within 40 mm of the piece, else none
closing again  the same before the next shutting, after the jaws were open again for half a second
wandering      up to two, 2 s or more apart and 1 s from the others, jaws not shut: the hand has stayed within 20 mm of where it is for the last 1.5 s, is 15 to 60 mm beside the piece and 10 to 70 mm over it.
               Only here the piece may be out of view: training must then leave out the wrist roll until it is seen
Left out and counted: a moment (other than wandering) that shows under 150 pixels of the piece (320x240), so no answer turns to what is not seen; a hand with the piece between its jaws already.
A hand that is held up (order 4 mm or more under it, still for 0.1 s, touching something) goes straight up first, then over, down and closes (displaced_hands.UpFirst). All others get the usual smallest move.
"""
import argparse
from collections import Counter
import functools
import json
from pathlib import Path
import sys
import time
import types

import continue_commands as commands  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT, reserved_piles
import displaced_hands
from look_first_replan import of_machine, patient, with_engine
from planner_takeover import advance
from so101 import arm_planner as planner
from so101 import command_continuation, demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.policy_trial import PolicyTrial

OVER, BESIDE, PIXELS, OPEN_TICKS, GAP = .025, .04, 600, 250, 250
UNDER, STILL = .004, .0005


def held_up(arm, told, joints, tick):
    """Whether the hand stands on something at ``tick``; what it touches is for the simulation to say."""
    here = arm.site(joints[tick])
    return bool(tick >= 50 and here[2] - arm.site(told[tick - 1])[2] >= UNDER and np.linalg.norm(here[:3] - arm.site(joints[tick - 50])[:3]) < STILL)


def moments(arm, told, joints, ticks, first, centre):
    """``{decision: name}``. ``told`` and ``joints`` per tick, ``ticks`` of the decisions, ``centre`` of the piece at the start."""
    closed = told[:, 5] < grasping.SHUT
    begins = [t for t in range(first + 1, len(told)) if closed[t] and not closed[t - 1]]
    first_shut = begins[0] if begins else None
    again = next((t for t in begins[1:] if t - OPEN_TICKS >= first and not closed[t - OPEN_TICKS:t].any()), None)
    hands = np.array([arm.site(joints[t])[:3] for t in ticks])
    before = lambda tick: max((k for k, t in enumerate(ticks) if t < tick), default=None)
    chosen = {}
    if first_shut is not None:
        end = before(first_shut)
    else:
        still = [k for k in range(1, len(ticks)) if np.linalg.norm(hands[k] - hands[k - 1]) < .003 and np.linalg.norm(hands[k][:2] - centre[:2]) < BESIDE]
        end = still[-1] if still else None
    if end is None:
        return chosen
    low = arm.site(joints[first_shut])[2] if first_shut is not None else hands[end][2]
    over = [k for k in range(end) if hands[k][2] - low >= OVER and ticks[end] - ticks[k] >= GAP and np.linalg.norm(hands[k][:2] - centre[:2]) < 3 * BESIDE]
    if over:
        chosen[over[-1]] = 'hover'
    chosen[end] = 'closing'
    if again is not None and (k := before(again)) is not None and k > end:
        chosen[k] = 'closing again'
    return chosen


def wandering(arm, told, joints, ticks, first, pieces, taken):
    """Decisions at which the hand lingers beside the piece. ``pieces``: its place at each decision."""
    found, last = [], 750
    for k, tick in enumerate(ticks):
        if tick - last < first or told[max(0, tick - last):tick, 5].min() < grasping.SHUT:
            continue
        here = arm.site(joints[tick])[:3]
        beside, over = np.linalg.norm(here[:2] - pieces[k][:2]), here[2] - pieces[k][2]
        if not (.015 <= beside <= .060 and .010 <= over <= .070) or any(abs(ticks[j] - tick) < 500 for j in taken) or any(tick - ticks[j] < 1000 for j in found):
            continue
        if max(np.linalg.norm(arm.site(joints[t])[:3] - here) for t in range(tick - last, tick, 50)) < .020:
            found.append(k)
            if len(found) == 2:
                break
    return {k: 'wandering' for k in found}


def places(motion, ticks, target):
    """Where the piece is at each decision."""
    frames = np.clip(np.searchsorted(motion['time_s'], np.asarray(ticks) * DT - 1e-6), 0, len(motion['time_s']) - 1)
    return motion['body_poses_xyz_wxyz'][frames, target, :3].astype(float)


def files(folder, attempt):
    with np.load(folder / 'motion' / f'{attempt}.npz', allow_pickle=False) as file:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad', 'body_poses_xyz_wxyz', 'time_s')}
    with np.load(folder / 'decisions' / f'{attempt}.npz', allow_pickle=False) as file:
        return motion, [(round(float(t) / DT), np.asarray(plan, float)) for t, plan in zip(file['time_s'], file['plan_rad'])]


def failed(folder):
    return [line for line in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()) if line['command'] == 'grasp' and not line['success'] and line['motion']]


def state_of(args, arm, name, seed, rng):
    """``explore``'s states for one attempt."""
    folder, attempt = args.own_attempts, name.split('/')[-1]
    line = next(row for row in failed(folder) if row['attempt'] == attempt)
    recording = commands.load_trajectory(args.data / 'trajectories' / line['trajectory'])
    names, hashes = reserved_piles(args.data)
    if recording.doc['pile_id'] in names or recording.doc['pile_sha256'] in hashes:
        raise ValueError('a reserved pile')
    motion, taken = files(folder, attempt)
    told, joints, target = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), recording.command['target_index']
    if line.get('target', target) != target:
        raise ValueError('another piece than the recording asks for')
    trial = PolicyTrial(arm, recording, None, line['late'], dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
    first, ticks = len(trial.demo.recorder.requested), [tick for tick, _ in taken]
    chosen = moments(arm, told, joints, ticks, first, motion['body_poses_xyz_wxyz'][0][target])
    chosen.update(wandering(arm, told, joints, ticks, first, places(motion, ticks, target), chosen))
    for k, moment in sorted(chosen.items()):
        tick, plan = taken[k]
        if off := advance(trial, motion, tick):
            raise RuntimeError(f'the attempt does not repeat: {off} rad at tick {tick}')
        recorder, world = trial.demo.recorder, trial.demo.world
        poses = np.asarray(world.poses(), float)
        scene = planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes)
        pixels, touched = int(planner.WristViewAside(arm, scene).seen(joints[tick], poses)[target]), set(grasping.arm_touches(world))
        up = bool(touched) and held_up(arm, told, joints, tick)
        note = dict(moment=moment, pixels=pixels // 4, held_up=up, touches=sorted(map(int, touched)), pieces=len(poses), order_under_mm=round(float((arm.site(joints[tick])[2] - arm.site(told[tick - 1])[2]) * 1e3), 1))
        why = 'too little in view' if pixels < PIXELS and moment != 'wandering' else 'has it between the jaws' if grasping.both_jaws_press(recorder) else None
        if why:
            args.lost.append(dict(note, why=why))
            continue
        GOES['up'] = up
        state = dict(id=f"{folder.name.removeprefix('attempts-')}-{attempt}-{k}", recording=line['trajectory'], late=line['late'], tick=tick, policy_from_tick=first, shift_mm=0., seed=seed, weights=line['weights'], moment=moment, decision=int(k),
                     policy=dict(set=folder.name, attempt=attempt, decision=int(k), of=len(taken), success=False, start=line['kind'], furthest=line['outcome']['furthest']), made=f'own attempt, {moment}' + (', held up' if up else ''), miss=note)
        yield recording, trial, state, np.clip(plan, trial.limits[:, 0], trial.limits[:, 1]), lambda again: advance(again, motion, min(tick + 100, len(told))) == 0


GOES = dict(up=False)


def goings(command, begin, **state):
    if GOES['up']:
        return displaced_hands.up_first(command, begin)
    return displaced_hands.at_once(command, begin, **dict(state, closing=False))  # The policy was wrong to close here; whether closing is right the planner sees for itself.


def own_work(job):
    args, name, seed = job
    args.lost = []
    demo_recorder.time = types.SimpleNamespace(perf_counter=time.process_time)
    commands.time = types.SimpleNamespace(time=time.process_time, strftime=time.strftime, sleep=time.sleep)
    write = patient(commands.write_result)
    commands.write_result = lambda path, result: write(path, dict(result, left_moments=args.lost))
    commands.load_trajectory = with_engine(patient(functools.partial(commands.load_trajectory, piles=args.data / 'piles', robots=args.data / 'robot')))
    commands.whole_state, command_continuation.goings = state_of, goings
    return commands.work(job)


def count(data, folder):
    demo_recorder.engine(wheels=data / 'engine')
    arm, found, rows = planner.Arm(str(data / 'robot' / ROBOT)), Counter(), failed(folder)
    for line in rows:
        motion, taken = files(folder, line['attempt'])
        told, joints, ticks = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), [t for t, _ in taken]
        chosen = moments(arm, told, joints, ticks, line['outcome']['late_start']['tick'], motion['body_poses_xyz_wxyz'][0][line['target']])
        chosen.update(wandering(arm, told, joints, ticks, line['outcome']['late_start']['tick'], places(motion, ticks, line['target']), chosen))
        found['no moment'] += not chosen
        for k, name in chosen.items():
            found[name + (', held up' if held_up(arm, told, joints, ticks[k]) else '')] += 1
    print(len(rows), 'failed grasps;', dict(found))


def table(out):
    results = [json.loads(path.read_text()) for path in (out / 'states').glob('*.json')]
    rows = [(state, row) for result in results for state in result['states'] for row in state.get('rows', ())]
    print(len(results), 'attempts,', len(rows), 'moments,', sum(bool(row.get('saved')) for _, row in rows), 'recordings; process seconds per attempt', round(float(np.mean([r['seconds'] for r in results] or [0]))))
    print('errors:', Counter(str(r['error'])[:70] for r in results if 'error' in r).most_common(6))
    print('left out:', Counter((m['moment'], m['why']) for r in results for m in r.get('left_moments', ())).most_common())
    for name in sorted({state['made'] for state, _ in rows}):
        some = [row for state, row in rows if state['made'] == name]
        print(f"  {name}: {sum(bool(row.get('saved')) for row in some)} of {len(some)}; answers {dict(Counter(row['kind'] for row in some if row.get('saved')))}; none: {Counter(str(row.get('left_out') or row['why'])[:60] for row in some if not row.get('saved')).most_common(4)}")


def main():
    if sys.argv[1] == 'moments':
        return count(*map(Path, sys.argv[2:4]))
    if sys.argv[1] == 'table':
        return table(Path(sys.argv[2]))
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('--processes', type=int, default=6)
    parser.add_argument('--limit', type=Path)
    parser.add_argument('--first', type=int)
    args = parser.parse_args(sys.argv[2:])
    args.out.mkdir(parents=True, exist_ok=True)
    listed = args.out / 'jobs.txt'
    listed.write_text(''.join(f"{args.attempts.name}/{line['attempt']}\n" for line in failed(args.attempts)[:args.first]))
    for path in (args.out / 'states').glob('*.json'):
        if of_machine(path):
            path.unlink()
    in_own_process = commands.in_own_process

    def started(job):
        job[0].own_attempts = args.attempts.resolve()
        return in_own_process(job, own_work)
    commands.in_own_process, commands.write_result = started, patient(commands.write_result)
    sys.argv = ['continue_commands.py', str(args.data), str(args.out), '--whole', str(listed), '--own-only', '--processes', str(args.processes), *(['--limit', str(args.limit)] if args.limit else [])]
    commands.main()


if __name__ == '__main__':
    main()
