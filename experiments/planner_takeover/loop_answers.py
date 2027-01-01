"""Answers to a policy's own plays at the piece, made fast: which moments, and shift and turn into the nearest right grasp, closing without a wait.

usage: loop_answers.py ATTEMPTS OUT --not-piles FILE ... [--processes 6] [--watch]     ATTEMPTS: other-commands/ROUND/attempts; OUT: other-commands/NAME/before-lift. Goes on where it stopped; --watch: until ATTEMPTS/CLOSED

From every failed grasp at most two decisions before the piece is lifted, a second or more apart (a2941810, 31 Dec):
stands wrong    the first at which the hand stands open at the piece and plans to stay (4 mm, 6 degrees), but fits no right grasp
closes empty    the last open one before the first closing that would meet nothing, or another piece; where the hand touches another piece by then, the last one before that
aims wrong      if there is neither: the first at the piece whose plan ends more than 10 mm or 15 degrees from every right grasp
From one in five of those that succeeded (by a hash of its name) the first decision at the piece, whatever it is: "at the piece, succeeded".
"At the piece": hand point within 40 mm of the piece's surface, jaws open. "Fits": 6 mm and 12 degrees. Right grasps: every one that the planner's fingers and arm fit, half-turn twins too; kept as ``correction.right_grasps``.
Left out: hands that touch another piece or are held up by something (no ways up and over), and what the planner cannot do in a few tries. OUT/states/ATTEMPT.json has everything looked at.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import types

import side_scenes as side  # First: sets thread counts before numpy.
import numpy as np
from scipy.spatial import cKDTree

import flowing
from guard import guard_piles
import new_starts
from other_targets import judged, reserved_piles
from own_attempts import held_up, lift_tick
from planner_takeover import Moment, at_decision, at_frames, keep_correction
from practice_pick import last as last_touch
from rl_starts import ask_only
from so101 import arm_planner as planner
from so101 import command_continuation
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import Slot
from so101.policy_trial import PolicyTrial
from so101.trajectory_data import load_trajectory
from stand_mass import switches
from turned_near_piece import fitting_as_asked as fitting

turning = side.turning
NEAR, STAYS, FITS, AIMS, APART, ONE_IN, MOST, EMPTIES = .04, (.004, 6.), (.006, 12.), (.010, 15.), 1., 5, 4, 3
UNSEEN = 'not in view yet'
PIXELS = 200  # Of the ordered piece in the picture: with fewer it counts as not in view.
DATA = Path('/mnt/data/lego-planner-takeover')
AFTER = False  # Set by --after in every process: the decisions right after empty closings, at most two a play.


class FlowingPlace(flowing.Flow, command_continuation.Place):
    """The same grasp, only one with which the goal can be reached, and on to the goal."""


class CarefulPlace(flowing.KeepsOthers, FlowingPlace):
    pass


class CarefulGrasp(flowing.KeepsOthers, flowing.Flowing):
    pass


def untouched(line, told, tick, first):
    """Whether the hand has touched nothing and the jaws have not closed from decision ``first`` up to ``tick``."""
    shut = told[first:tick + 1, 5] < grasping.SHUT
    return not shut.any() and not any(touches for at, touches in line['outcome']['touches']['rows'] if first <= at <= tick)


def apart(site, fits):
    """Metres and degrees from the hand ``site`` to the right grasp nearest to it, by the planner's cost."""
    rows = [(np.linalg.norm(place - site[:3]), grasping.turn_between(turn, site[3:])) for place, turn, _ in fits]
    away, turn = min(rows, key=lambda row: row[0] + grasping.LEVER * row[1])
    return float(away), math.degrees(turn)


def look(arm, line, recording, motion, taken):
    """``([(decision, moment, right grasps)], what was seen)`` of one play."""
    told, joints, poses, times = (motion[key].astype(float) for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad', 'body_poses_xyz_wxyz', 'time_s'))
    target, part = line['target'], recording.pile.part_bytes[line['target']]
    until, chosen, seen, known = lift_tick(motion, part, target) or len(joints), [], [], {}
    cloud = planner.surface_points(part)
    ticks = [round(float(s) / DT) for s in taken['time_s']]
    body = lambda tick: poses[min(len(poses) - 1, int(np.searchsorted(times, tick * DT - 1e-6)))]

    def at(tick):
        now = body(tick)
        site = arm.site(joints[tick])
        return site, float(np.linalg.norm(cloud @ planner.rotation(now[target, 3:]).T + now[target, :3] - site[:3], axis=1).min())

    def right(tick):
        if tick not in known:
            known[tick] = fitting(arm, planner.Scene(recording.pile.part_bytes, body(tick), recording.static_boxes), target, arm.site(joints[tick]), joints[tick])
        return known[tick]
    rows = line['outcome']['touches']['rows']
    clear = lambda tick: not any(piece != target for _, piece, *_ in last_touch(rows, tick)) and not (last_touch(rows, tick) and held_up(arm, told, joints, tick))  # Later ones can only be answered by going up and over.
    if AFTER:  # The decision right after an empty closing: jaws shut or just opening, the hand still down.
        for tick in [tick for tick in range(ticks[0] + 1, min(until, len(told))) if told[tick, 5] < grasping.SHUT <= told[tick - 1, 5]]:
            later = next((k for k, at_tick in enumerate(ticks) if at_tick >= tick + round(.15 / DT) and at_tick < min(until, len(joints))), None)
            if later is None:
                break
            site, now, there = arm.site(joints[ticks[later]]), body(ticks[later]), planner.rotation(body(ticks[later])[target, 3:])
            meets = arm.contact(site[:3], planner.rotation(site[3:]), cKDTree(cloud @ there.T + now[target, :3]))
            holds = target in {piece for _, piece, *_ in last_touch(rows, ticks[later])}
            seen.append(dict(tick=tick, after=later, jaws=float(joints[ticks[later], 5]), holds=holds))
            if holds or joints[ticks[later], 5] > .12 or at(ticks[later])[1] >= NEAR or not clear(ticks[later]):
                continue  # It has it, or is open again already, or away, or something else is in the way.
            if all(abs(ticks[later] - ticks[k]) * DT >= APART for k, *_ in chosen) and (fits := right(ticks[later])):
                chosen.append((later, 'after an empty closing', fits))
            if len(chosen) == 2:
                break
        return chosen, seen
    near = [k for k, tick in enumerate(ticks) if 0 < tick < min(until, len(joints)) and told[tick - 1, 5] >= grasping.SHUT and at(tick)[1] < NEAR and clear(tick)]
    place, empties = line['command'] == 'place', 0
    look.near, look.right = near, lambda k: right(ticks[k])  # For who needs other moments, should these get no answer.
    look.free = [k for k, tick in enumerate(ticks) if 0 < tick < min(until, len(joints)) and told[tick - 1, 5] >= grasping.SHUT and clear(tick)]
    if line['success'] and not place:
        return [(near[0], 'at the piece, succeeded', right(ticks[near[0]]))] if near else [], seen
    for k in near if not place else ():
        plan = taken['plan_rad'][k].astype(float)
        here, ends = at(ticks[k])[0], [arm.site(q) for q in plan[[15, 32, 49]]]
        if grasping.shut(plan) is None and all(np.linalg.norm(end[:3] - here[:3]) < STAYS[0] and math.degrees(grasping.turn_between(end[3:], here[3:])) < STAYS[1] for end in ends):
            fits = right(ticks[k])
            off = apart(here, fits) if fits else None
            seen.append(dict(decision=k, stands=True, off=off))
            if off and (off[0] > FITS[0] or off[1] > FITS[1]):
                chosen.append((k, 'stands wrong', fits))
                break
    begins = [tick for tick in range(ticks[0] + 1, min(until, len(told))) if told[tick, 5] < grasping.SHUT <= told[tick - 1, 5]]
    for tick in begins:
        site, now = arm.site(joints[tick]), body(tick)
        meets = arm.contact(site[:3], planner.rotation(site[3:]), cKDTree(cloud @ planner.rotation(now[target, 3:]).T + now[target, :3]))
        empty = meets is None or joints[tick][5] < meets - grasping.MEETS_STEP
        seen.append(dict(tick=tick, closes=True, empty=empty))
        if empty:
            before = [k for k in near if ticks[k] < tick]
            empties += 1
            if before and all(abs(ticks[before[-1]] - ticks[k]) * DT >= APART for k, *_ in chosen) and (fits := right(ticks[before[-1]])):
                chosen.append((before[-1], 'closes empty', fits))
            if not place or len(chosen) == EMPTIES:
                break
    if place and line['success'] and empties < 2:
        return [], seen  # One that did well enough.
    if not chosen:
        for k in near:
            plan = taken['plan_rad'][k].astype(float)
            row, fits = grasping.shut(plan), right(ticks[k])
            if fits and ((off := apart(arm.site(plan[-1 if row is None else row]), fits))[0] > AIMS[0] or off[1] > AIMS[1]):
                chosen.append((k, 'aims wrong', fits))
                break
    return sorted(chosen, key=lambda row: row[0]), seen


def answer(args, arm, folder, line, recording, motion, taken, k, name, fits):
    tick, target, attempt = round(float(taken['time_s'][k]) / DT), line['target'], line['attempt']
    told, joints = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float)

    def replay():
        return PolicyTrial(arm, recording, None, line['late'], dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
    trial = at_decision(folder, attempt, arm, tick, motion, replay)
    recorder, start = trial.demo.recorder, joints[tick]
    hand, touched = arm.site(start), {int(body) - 1 for _, body, *_ in recorder.world.current_arm_contacts()}
    scene = planner.Scene(trial.demo.scene.parts, np.asarray(trial.demo.world.poses(), float), trial.demo.scene.walls)
    row = dict(decision=k, moment=name, touches=sorted(touched), begun_from=trial.begun_from)
    if touched - {target}:
        return dict(row, result='touches something else')
    if held_up(arm, told, joints, tick) and touched:
        return dict(row, result='held up')
    if grasping.both_jaws_press(recorder):
        return dict(row, result='has it between the jaws')
    pixels, share = turning.in_view(arm, scene, target, start, scene.poses)
    nearest, _ = side.right_grasp(arm, scene, target, start)
    if nearest is None:
        return dict(row, result='no grasp fits')
    level, above = side.beside(arm, start, nearest)
    away, turn = apart(hand, fits)
    row.update(off=dict(beside_mm=round(float(np.linalg.norm(level)) * 1e3, 1), high_mm=round(above * 1e3, 1), roll_deg=round(math.degrees(float(nearest['at'][4] - start[4])), 1), away_mm=round(away * 1e3, 1), turn_deg=round(turn, 1)),
               pixels=int(pixels), inside=round(share, 2), near_switch=switches(arm, start, fits))
    if pixels < PIXELS:  # Taught only on the way in; training leaves the roll out until the piece is seen.
        if not untouched(line, told, tick, round(float(taken['time_s'][0]) / DT)):
            return dict(row, result='piece not in view')
        name = row['moment'] = UNSEEN
    moment, slot, tries, going = Moment(trial), Slot(), [], None
    demo_recorder.ATTEMPT_LIMIT, place = (180., True) if line['command'] == 'place' else (90., False)
    make, pushed, done = CarefulPlace if place else CarefulGrasp, [], lambda report: report['success'] and (report['kind'] != 'back up' or AFTER)
    for report, going in grasping.corrections(lambda: slot.begin(moment), hand, 2, most=MOST, make=make):
        tries.append(report)
        if report['why'] in flowing.PUSHED and isinstance(going.demo.plan, dict) and 'site' in going.demo.plan:
            pushed.append(dict(going.demo.plan))
        if report['success'] or report['kind'] == 'back up' and not AFTER:
            break
    if pushed and not done(tries[-1]):
        for report, going in flowing.detours(lambda: slot.begin(moment), hand, False, make, pushed):
            tries.append(report)
    demo_recorder.ATTEMPT_LIMIT = turning.PATIENT_S
    last = tries[-1] if tries else dict(success=False, why='nothing tried', kind=None)
    if not last['success'] or last['kind'] == 'back up' and not AFTER:
        return dict(row, result='planner fails: ' + ('only by backing up' if last['success'] else str(last['why'])[:60]))
    label = f"{folder.parent.name}-{attempt}-{k}"
    facts, = judged(dict(name=label, decision=0, tick=tick, time_s=0., target=target, success=True, kind=last['kind'], why=None, tries=tries, stage='before contact', moved_mm=0.), going, arm)
    chosen, left = turning.choose([facts])
    if not chosen:
        return dict(row, result='left out: ' + next(why for why, n in left.items() if n))
    right = row['off']['beside_mm'] <= 6 and abs(row['off']['high_mm']) <= 6 and turn <= 5
    extra = dict(moment=facts['moment'], state_repeats=True, attempt=f'{folder.parent.name}/{attempt}', source_state='attempt', made=f"own {line['command']}, " + ('right already' if right else 'stands free'), same_state=dict(id=label), play_moment=name,
                 play_success=bool(line['success']), policy=dict(set=folder.parent.name, attempt=attempt, decision=int(k), of=len(taken['time_s']), success=bool(line['success']), start=line.get('kind'), furthest=line['outcome'].get('furthest')),
                 side=dict(id=label, place=name, way='stand', off=row['off'], source=line['trajectory'], piece=int(target), own=None), flow='arrived', near_switch=row['near_switch'],
                 right_grasps=[[*np.round(np.r_[site, quat], 5).tolist(), round(math.degrees(way), 1)] for site, quat, way in fits])
    limits = trial.limits
    saved = keep_correction(types.SimpleNamespace(data=DATA / 'data', corrections=args.out), dict(name=label, recording=line['trajectory'], late=line['late'], weights=line['weights'], motion=str(folder / 'motion' / f'{attempt}.npz')), recording,
                            dict(decision=int(k), tick=tick, tries=tries, kind=last['kind']), going, np.clip(taken['plan_rad'][k].astype(float), limits[:, 0], limits[:, 1]), line['outcome']['late_start']['tick'], None if place else target, extra)
    return dict(row, result='works', kind=last['kind'], saved=saved)


ARMS = []


def opened(folder, line):
    """``(arm, recording, motion, decisions)`` of one play."""
    if not ARMS:  # One for a process: it remembers what it was asked about hands and joints.
        ARMS.append(new_starts.begin(DATA / 'data'))
    arm, = ARMS
    arm.slanted = False
    recording = load_trajectory(DATA / line.get('recordings', 'data') / 'trajectories' / line['trajectory'], piles=DATA / 'data/piles', robots=DATA / 'data/robot')
    if line['command'] == 'place':  # With its goal, as recorded.
        arm.slanted = True
        if recording.command['phrase'] != 'place' or recording.command['target_index'] != line['target']:
            raise ValueError('another piece or command than the recording asks for')
    else:
        recording.command = dict(phrase='grasp', target_index=line['target'], goal_xy=None)
    with np.load(folder / 'motion' / f"{line['attempt']}.npz") as file:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad', 'body_poses_xyz_wxyz', 'time_s')}
    with np.load(folder / 'decisions' / f"{line['attempt']}.npz") as file:
        taken = {key: file[key] for key in ('time_s', 'plan_rad')}
    return arm, recording, motion, taken


def study(job):
    global AFTER
    args, line = job
    AFTER = args.after
    began, rows, seen, folder = time.process_time(), [], [], args.attempts
    try:
        arm, recording, motion, taken = opened(folder, line)
        chosen, seen = look(arm, line, recording, motion, taken)
        for k, name, fits in chosen:
            rows.append(answer(args, arm, folder, line, recording, motion, taken, k, name, fits) if fits else dict(decision=k, moment=name, result='no grasp fits'))
    except Exception as error:
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc()))
    seconds = round(time.process_time() - began, 1)
    (args.out / 'looked' / f"{line['attempt']}.json").write_text(json.dumps(dict(attempt=line['attempt'], pile=line['pile'], target=line['target'], success=line['success'], rows=rows, seen=seen, seconds=seconds), default=float, indent=1))
    return line['attempt'], 'succeeded' if line['success'] else 'failed', [(row.get('moment'), row['result'][:60]) for row in rows], seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--not-piles', type=Path, nargs='+', required=True)
    parser.add_argument('--processes', type=int, default=6)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--places', action='store_true', help='the places instead of the grasps: up to EMPTIES of their empty closings, of those that succeeded only where there were two or more')
    parser.add_argument('--after', action='store_true', help='grasps and places, failed or not: the decision after every empty closing, jaws still shut')
    args = parser.parse_args()
    assert not args.attempts.parent.name.startswith('standard'), 'the measure is never taught'
    (args.out / 'looked').mkdir(parents=True, exist_ok=True)
    for name in ('piles', 'robot', '.rust-pile-flat-index.json'):
        if not (args.out / name).is_symlink():
            (args.out / name).symlink_to(Path('../../../data') / name)
    barred = reserved_piles(DATA / 'data')[0] | guard_piles(DATA / 'data') | set(json.loads((DATA / 'other-commands/dagger-7/barred-piles.json').read_text())['barred']) | set().union(*(path.read_text().split() for path in args.not_piles))
    asked, words = set(), Counter()

    def lines():
        """The plays to look at, as they come."""
        while True:
            closed = (args.attempts / 'CLOSED').exists()
            path = args.attempts / 'attempts.jsonl'
            for line in map(json.loads, path.read_text().rpartition('\n')[0].splitlines() if path.exists() else []):
                key = line['attempt']
                if key in asked:
                    continue
                asked.add(key)
                if line['command'] not in (('grasp', 'place') if args.after else ('place',) if args.places else ('grasp',)) or not line.get('motion', True) or line['pile'] in barred or ask_only(line['pile']):
                    words['not for this'] += 1
                elif not args.places and not args.after and line['success'] and int(hashlib.sha256(key.encode()).hexdigest(), 16) % ONE_IN:
                    words['succeeded, not drawn'] += 1
                elif not (args.out / 'looked' / f'{key}.json').exists():
                    yield args, line
            if closed or not args.watch:
                return
            time.sleep(5)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=8) as pool:
        for row in pool.imap_unordered(study, lines(), chunksize=1):
            print(*row, flush=True)
    print(dict(words), flush=True)


if __name__ == '__main__':
    main()
