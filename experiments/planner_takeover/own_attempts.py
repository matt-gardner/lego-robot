"""Corrections of a policy's own failed grasps, also those inside places, while it still plays.

usage: own_attempts.py run DATA OUT ATTEMPTS [--processes 6] [--limit FILE] [--first N] [--watch]     goes on where it stopped; checks and files of continue_commands.py
       own_attempts.py moments DATA ATTEMPTS                                                          only counts the moments, no simulation
       own_attempts.py table OUT

ATTEMPTS is a collection's folder (``attempts.jsonl``, ``motion``, ``decisions``). With --watch it is read again every 3 s: an attempt is taken once its line is there and both its files can be read, and the run ends when ATTEMPTS
has a file CLOSED and nothing is left. Only failed attempts on training piles. A place counts until its piece is first lifted, its lowest point 5 mm over where it lay (what comes later is 05e6eddd's); a closing that led to
the lift is none that failed.
Moments, each a decision of the policy, at most three (MOMENTS in the environment): the closing, and of the others that there are one after the other in turns:
closing      the last one before the jaws are first told to shut; if they never are, the last one where the hand stands within 40 mm of the piece
missed       the first one at least half a second after a closing that did not hold the piece, the jaws still shut: open again and go to the grasp
wandering    the first one, 1 s from the others, jaws not shut: the hand has stayed within 20 mm of where it is for 1.5 s, is 15 to 60 mm beside the piece and 10 to 70 mm over it
blocked      the first one, 1 s from the others, at which the hand is held up
hover        only without wandering: the last one with the hand still 25 mm or more over where it first closed, at least half a second before the closing
elsewhere    only if there is none of these and the piece was never lifted: the one with the hand nearest to the piece, however far
Left out and counted: a moment (other than wandering, missed and elsewhere) with the hand within 40 mm beside the piece that shows under 150 pixels of it (320x240); a hand that has the piece between its jaws. Where the piece is not in view, training must leave out the wrist
roll until it is (frames.json of next_set_handover.py).
A hand that is held up (order 4 mm or more under it, still for 0.1 s, touching something) goes straight up first, then over, down and closes (displaced_hands.UpFirst). All others get the usual smallest move and never close where
they stand: the policy has just failed from there.
"""
import argparse
from collections import Counter
import functools
import hashlib
import heapq
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import types

import continue_commands as commands  # First: sets thread counts before numpy.
import numpy as np
from scipy.spatial import cKDTree

from collect_trajectories import ROBOT, reserved_piles
import displaced_hands
from from_rest import Judge
from guard import guard_piles
import hemmed_try
from look_first_replan import of_machine, patient, with_engine
import place_error
from planner_takeover import OTHER_BUILD, advance, at_decision, at_frames
from so101 import arm_planner as planner
from so101 import command_continuation, demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.policy_trial import PolicyTrial

OVER, BESIDE, PIXELS, GAP, APART, MOST, LIFTED = .025, .04, 600, 250, 500, int(os.environ.get('MOMENTS', 3)), .005
UNDER, STILL = .004, .0005
HELD, HELD_ONLY = os.environ.get('HELD') in ('1', 'only'), os.environ.get('HELD') == 'only'  # Whether held-up hands are corrected at all; training does not use them for now, because they do not close where all other hands would. only: with RANKS, just the moments left out as held up otherwise.
EARLY, ABOVE = os.environ.get('EARLY') == '1', .003  # With HELD=only: not the held-up moments but those of ``early``.
SLOW = float(os.environ.get('SLOW', 1))  # Processors at low priority (nice 10 and more) do about a third of the work in the same processor time; 3 makes up for it.
LIMITS = dict(grasp=(90. * SLOW, 180. * SLOW), place=(110. * SLOW, 220. * SLOW))  # Processor's seconds for one way tried, and for all ways of a moment.
FREE = os.environ.get('FREE') == '1'  # Only the moments of ``before_held``.
EXTRA = os.environ.get('EXTRA') == '1'  # Its "last free" besides the others, for a held-up closing, if no other attempt waits.
RIGHT = int(os.environ.get('RIGHT', 0))  # So many moments of ``right_already`` besides the others; with ONLY_RIGHT=1 nothing else.
ONLY_RIGHT = os.environ.get('ONLY_RIGHT') == '1'
SKIP = os.environ.get('SKIP')  # With RANKS: a folder ``states`` of a set that is handed over; what it has is not done again.
ONLY = set(Path(os.environ['ONLY']).read_text().splitlines()) if os.environ.get('ONLY') else None  # With RANKS: a file with lines "ATTEMPT RANK"; nothing else is done (redo_hover.py).
SEARCH_S = 20.  # Processor's seconds to look for them in one attempt.
AGAIN = os.environ.get('AGAIN') == '1'  # Only the moments whose simulation was too slow in the round's own corrections.
RANKS = int(os.environ.get('RANKS', 0))  # With --watch: up to so many moments of an attempt, each a job of its own; the first of every attempt goes before the second of any (``ranked``).
FROM_REST = os.environ.get('FROM_REST') == '1'  # With RANKS: only the moments of ``from_rest``.
WAY_ONLY = os.environ.get('WAY_ONLY') == '1'  # With FROM_REST: of these only "under way".
HEMMED = os.environ.get('HEMMED') == '1'  # Where no usual way works for a hand that touches nothing: the ladder of hemmed_try.py, which shoves neighbours farther and closes at a slant.


def right_already(arm, recording, motion, ticks, first, not_these, most):
    """Up to ``most`` decisions at which the hand is right already and the jaws are open: at most 15 mm beside and above the nearest fitting grasp and 5 degrees off. Before the piece is first lifted, also after a closing
    that missed; 1 s apart, drawn by the attempt's own digest. Training needs them beside the many that turn far; the planner may close where such a hand stands."""
    place_error.ARM = arm
    target, part = recording.command['target_index'], recording.pile.part_bytes[recording.command['target_index']]
    told, joints, poses = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), motion['body_poses_xyz_wxyz'].astype(float)
    lifted, judge, cloud = lift_tick(motion, part, target), Judge(recording, target), planner.surface_points(part)
    known = [k for k, tick in enumerate(ticks) if first <= tick < (len(told) if lifted is None else lifted) and k not in not_these and told[max(0, tick - 1), 5] > grasping.SHUT and not held_up(arm, told, joints, tick)]
    seed = int(hashlib.sha256(motion['requested_joint_targets_rad'].tobytes()).hexdigest()[8:16], 16)
    found = []
    def enough(*_):
        raise TimeoutError
    before = signal.signal(signal.SIGPROF, enough)
    signal.setitimer(signal.ITIMER_PROF, SEARCH_S * SLOW)  # Where no grasp fits, one look can take minutes.
    try:
        for k in np.random.default_rng(seed).permutation(known):
            k = int(k)
            if len(found) == most:
                break
            if any(abs(ticks[k] - ticks[j]) < APART for j in found):
                continue
            now = poses[min(len(poses) - 1, int(np.searchsorted(motion['time_s'], ticks[k] * DT - 1e-6)))]
            if np.linalg.norm(cloud @ planner.rotation(now[target, 3:]).T + now[target, :3] - arm.site(joints[ticks[k]])[:3], axis=1).min() > .07:
                continue
            at = judge(now, joints[ticks[k]])
            if at and at['level'] <= 15 and at['high'] <= 15 and abs(at['turn']) <= 5:
                found.append(k)
    except TimeoutError:
        pass
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, before)
    return found


def before_held(line, ticks, closing):
    """``{decision: name}`` for a hand that is held up at decision ``closing``: from where it could still have avoided that. By the contacts the player wrote down (every 5 ticks, the table is piece -1).

    before touching   the last decision before the arm first touches anything but the told piece
    last free         the last one before the closing at which it touches nothing at all
    """
    rows, target, first = line['outcome']['touches']['rows'], line['target'], line['outcome']['late_start']['tick']
    known = [k for k in range(closing) if ticks[k] >= first]
    other = next((tick for tick, touched in rows if any(piece != target for _, piece, *_ in touched)), None)
    found = {}
    if other is not None and other <= ticks[closing] and (early := [k for k in known if ticks[k] < other]):
        found[early[-1]] = 'before touching'
    at = lambda tick: next((touched for start, touched in reversed(rows) if start <= tick), [])
    if free := [k for k in known if not at(ticks[k])]:
        found[free[-1]] = 'last free'  # Both, if they are the same.
    return found


def early(arm, line, joints, ticks, held, taught=()):
    """Decisions from which hands that later were held up at the decisions ``held`` could still have come down freely: of each the last one at which nothing is touched and the hand is ``ABOVE`` or more over where it touches
    something next; after all of these the ones two decisions earlier, if the hand was 10 mm or 10 degrees elsewhere. Each once, 1 s or more from each other and from those of ``taught``, which have an answer already."""
    rows, first, found, before = line['outcome']['touches']['rows'], line['outcome']['late_start']['tick'], [], []
    at = lambda tick: next((touched for start, touched in reversed(rows) if start <= tick), [])
    site = lambda tick: arm.site(joints[min(tick, len(joints) - 1)])
    apart = lambda k: all(abs(ticks[k] - ticks[j]) >= APART for j in [*found, *taught])
    for stuck in held:
        for k in range(stuck - 1, -1, -1):
            if ticks[k] < first:
                break
            touch = next((start for start, touched in rows if start > ticks[k] and touched), None)
            if at(ticks[k]) or touch is None or site(ticks[k])[2] - site(touch)[2] < ABOVE:
                continue
            if apart(k):
                found.append(k)
            if k - 2 >= 0 and ticks[k - 2] >= first and not at(ticks[k - 2]) and (np.linalg.norm(site(ticks[k])[:3] - site(ticks[k - 2])[:3]) >= .010 or abs(np.degrees(joints[ticks[k], 4] - joints[ticks[k - 2], 4])) >= 10):
                before.append(k - 2)
            break
    chosen, before = [*found], [*dict.fromkeys(before)]
    for k in before:
        if all(abs(ticks[k] - ticks[j]) >= APART for j in [*chosen, *taught]):
            chosen.append(k)
    return chosen


def held_up(arm, told, joints, tick):
    """Whether the hand stands on something at ``tick``; what it touches is for the simulation to say."""
    here = arm.site(joints[tick])
    return bool(tick >= 50 and here[2] - arm.site(told[tick - 1])[2] >= UNDER and np.linalg.norm(here[:3] - arm.site(joints[tick - 50])[:3]) < STILL)


def lift_tick(motion, part, target):
    """The tick at which the piece is first lifted, or None."""
    poses, cloud = motion['body_poses_xyz_wxyz'][:, target].astype(float), planner.surface_points(part)
    low = np.array([(cloud @ planner.rotation(pose[3:]).T)[:, 2].min() + pose[2] for pose in poses])
    up = np.flatnonzero(low > low[0] + LIFTED)
    return round(float(motion['time_s'][up[0]]) / DT) if len(up) else None


def moments(arm, motion, ticks, first, target, command, part):
    """``{decision: name}`` for one failed attempt; ``ticks`` of its decisions, ``first`` of its own part."""
    told, joints = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float)
    lifted = lift_tick(motion, part, target) if command == 'place' else None
    until = len(told) if lifted is None else lifted
    closed = told[:until, 5] < grasping.SHUT
    begins = [t for t in range(first + 1, until) if closed[t] and not closed[t - 1]]
    if lifted is not None:
        begins, held_from = begins[:-1], begins[-1] if begins else until  # The last one took the piece.
        until = min(until, held_from)
    known = [k for k, t in enumerate(ticks) if first <= t < until]
    if not known:
        return {}
    hands = {k: arm.site(joints[ticks[k]])[:3] for k in known}
    frames = np.clip(np.searchsorted(motion['time_s'], np.asarray(ticks) * DT - 1e-6), 0, len(motion['time_s']) - 1)
    pieces = motion['body_poses_xyz_wxyz'][frames, target, :3].astype(float)
    beside = {k: np.linalg.norm(hands[k][:2] - pieces[k][:2]) for k in known}
    chosen = {}
    apart = lambda k: all(abs(ticks[j] - ticks[k]) >= APART for j in chosen)

    end = None
    if begins:
        end = max((k for k in known if ticks[k] < begins[0]), default=None)
    elif lifted is None:
        end = max((k for k in known[1:] if k - 1 in hands and np.linalg.norm(hands[k] - hands[k - 1]) < .003 and beside[k] < BESIDE), default=None)
    if end is not None:
        chosen[end] = 'closing'
    for shut in begins:
        missed = next((k for k in known if ticks[k] >= shut + GAP), None)
        if missed is not None and closed[shut:ticks[missed]].all() and missed not in chosen:
            chosen[missed] = 'missed'
            break
    lingers = next((k for k in known if ticks[k] - 750 >= first and apart(k) and .015 <= beside[k] <= .060 and .010 <= hands[k][2] - pieces[k][2] <= .070 and not closed[ticks[k] - 750:ticks[k]].any()
                    and max(np.linalg.norm(arm.site(joints[t])[:3] - hands[k]) for t in range(ticks[k] - 750, ticks[k], 50)) < .020), None)
    if lingers is not None:
        chosen[lingers] = 'wandering'
    if HELD and not HELD_ONLY and (stuck := next((k for k in known if apart(k) and not closed[ticks[k] - 1] and held_up(arm, told, joints, ticks[k])), None)) is not None:
        chosen[stuck] = 'blocked'
    if lingers is None and end is not None:
        low = arm.site(joints[begins[0]])[2] if begins else hands[end][2]
        over = [k for k in known if k < end and hands[k][2] - low >= OVER and ticks[end] - ticks[k] >= GAP and beside[k] < 3 * BESIDE and k not in chosen]
        if over:
            chosen[over[-1]] = 'hover'
    if not chosen and lifted is None:
        chosen[min(known, key=lambda k: np.linalg.norm(hands[k] - pieces[k]))] = 'elsewhere'
    # The closing always; the others take turns from attempt to attempt, so that few moments an attempt still give all kinds.
    others = sorted((k for k in chosen if chosen[k] != 'closing'), key=lambda k: ('missed', 'wandering', 'hover', 'blocked', 'elsewhere').index(chosen[k]))
    turn = int(hashlib.sha256(motion['requested_joint_targets_rad'].tobytes()).hexdigest()[:8], 16) % max(1, len(others))
    kept = [k for k in chosen if chosen[k] == 'closing'] + others[turn:] + others[:turn]
    if RANKS:  # More of the same kinds later on, 2 s from the others and the hand 10 mm or 10 degrees from where it was at each of them.
        roll = lambda k: abs(np.degrees(joints[ticks[k], 4]))
        fresh = lambda k: all(abs(ticks[j] - ticks[k]) >= 2 * APART and (np.linalg.norm(hands[j] - hands[k]) >= .010 or abs(roll(j) - roll(k)) >= 10) for j in chosen)
        for shut in begins:
            missed = next((k for k in known if ticks[k] >= shut + GAP), None)
            if missed is not None and closed[shut:ticks[missed]].all() and missed not in chosen and fresh(missed):
                chosen[missed] = 'missed'
                kept.append(missed)
        for k in known:
            if ticks[k] - 750 >= first and .015 <= beside[k] <= .060 and .010 <= hands[k][2] - pieces[k][2] <= .070 and not closed[ticks[k] - 750:ticks[k]].any() and fresh(k) \
                    and max(np.linalg.norm(arm.site(joints[t])[:3] - hands[k]) for t in range(ticks[k] - 750, ticks[k], 50)) < .020:
                chosen[k] = 'wandering'
                kept.append(k)
    return {k: chosen[k] for k in kept[:MOST]}


def from_rest(arm, recording, line, motion, ticks, first):
    """``[(decision, name)]`` for a failed try, in this order; for tries that began at rest, and for hands that stand ready and do not close:

    stands ready   up to two: the hand stands still with open jaws and the piece between them, so that closing right here would meet it. Of all such decisions before the first closing the one in the middle, then the first.
                   The only answer is to close at once from this very state; what does not lift the piece is left out
    under way      2 to 4 s before the first closing, or before the hand came to where it stood last if it never closes: nothing touched, and the hand still 25 mm or more beside the piece or 40 mm over where it stopped.
                   The answer goes all the way and closes on time. The one in the middle of those there are; if there is none, the last one that is earlier"""
    told, joints, target = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), recording.command['target_index']
    part, poses, found = recording.pile.part_bytes[target], motion['body_poses_xyz_wxyz'].astype(float), []
    lifted, shut = lift_tick(motion, part, target), told[:, 5] < grasping.SHUT
    until = len(told) - 1 if lifted is None else lifted
    closes = next((t for t in range(first + 1, until) if shut[t] and not shut[t - 1]), None)
    known = [k for k, tick in enumerate(ticks) if first <= tick < (closes or until)]
    site = lambda tick: arm.site(joints[min(tick, len(joints) - 1)])
    def stood_since(tick):
        here, start = site(tick), tick
        while start - 25 > first and np.linalg.norm(site(start - 25)[:3] - here[:3]) < .005 and abs(np.degrees(joints[start - 25, 4] - joints[tick, 4])) < 5:
            start -= 25
        return start
    body = lambda tick: poses[min(len(poses) - 1, int(np.searchsorted(motion['time_s'], tick * DT - 1e-6)))]
    cloud, ready = planner.surface_points(part), []
    for k in known:
        tick = ticks[k]
        if tick - 50 < first or np.linalg.norm(site(tick)[:3] - site(tick - 50)[:3]) >= .002 or shut[tick - 1]:  # Also a hand that is held up: there closing is the answer, not going up and over.
            continue
        now, hand = body(tick), site(tick)
        points = cloud @ planner.rotation(now[target, 3:]).T + now[target, :3]
        if np.linalg.norm(points - hand[:3], axis=1).min() < .05 and (meets := arm.contact(hand[:3], planner.rotation(hand[3:]), cKDTree(points))) is not None and joints[tick][5] >= meets:  # As ``Continuation.surrounds``.
            ready.append(k)
    if ready:
        found = [(k, 'stands ready') for k in dict.fromkeys([ready[len(ready) // 2], ready[0]])]
    rows, arrives = line['outcome']['touches']['rows'], closes or stood_since(until)
    free = lambda tick: not next((touched for start, touched in reversed(rows) if start <= tick), [])
    stop = site(arrives)
    far = [k for k in known if (arrives - ticks[k]) * DT >= 2 and free(ticks[k]) and (np.linalg.norm(site(ticks[k])[:2] - body(ticks[k])[target, :2]) >= .025 or site(ticks[k])[2] - stop[2] >= .04)]
    near = [k for k in far if (arrives - ticks[k]) * DT <= 4]
    if near or far:
        found.append(((near[len(near) // 2] if near else far[-1]), 'under way'))
    if WAY_ONLY:
        return [row for row in found if row[1] == 'under way']
    return found


def ranked(args, arm, recording, line, motion, ticks, first, rank):
    """``{decision: name}`` with the one moment of this rank, or nothing. Rank 1 is the first of ``moments`` whose hand is not held up; the others: one of ``right_already``, the rest of ``moments``, "last free" if the
    closing was held up, and more of ``right_already``. So every attempt can get its first answer before any gets its second, and one that is broken off loses one moment only."""
    told, joints, target = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), recording.command['target_index']
    if FROM_REST:
        return dict(from_rest(arm, recording, line, motion, ticks, first)[rank - 1:rank])
    known = moments(arm, motion, ticks, first, target, recording.command['phrase'], recording.pile.part_bytes[target])
    if HELD_ONLY:
        stuck = [(k, name) for k, name in known.items() if name != 'missed' and held_up(arm, told, joints, ticks[k])]
        if EARLY:
            taught = [state['decision'] for path in args.own_attempts.parent.glob(f"before-lift/states/attempts*-{line['attempt']}-*.json") for state in json.loads(path.read_text())['states'] if any(row.get('saved') for row in state['rows'])]
            return {k: 'before touching' for k in early(arm, line, joints, ticks, [k for k, _ in stuck], taught)[rank - 1:rank]}
        return dict(sorted(stuck, key=lambda row: row[1] != 'closing')[rank - 1:rank])
    held = [k for k, name in known.items() if name != 'missed' and held_up(arm, told, joints, ticks[k])] if not HELD else []
    usual = [(k, name) for k, name in known.items() if k not in held]
    if rank == 1:
        args.lost += [dict(moment=known[k], why='held up, not used now') for k in held]
        return dict(usual[:1])
    path = args.out / 'chosen' / f"{line['attempt']}.json"
    if path.exists():
        rows = json.loads(path.read_text())
    else:
        right = [(k, 'right already') for k in right_already(arm, recording, motion, ticks, first, known, 3)]
        free = [(k, name) for closing in held if known[closing] == 'closing' for k, name in before_held(line, ticks, closing).items() if name == 'last free']
        rows = right[:1] + usual[1:] + [row for row in free if all(abs(ticks[row[0]] - ticks[k]) >= APART for k, _ in usual + right)] + right[1:]
        path.parent.mkdir(exist_ok=True)
        partial = path.with_suffix(f'.{os.getpid()}')
        partial.write_text(json.dumps(rows))
        partial.rename(path)
    return dict(rows[rank - 2:rank - 1])


def files(folder, attempt):
    with np.load(folder / 'motion' / f'{attempt}.npz', allow_pickle=False) as file:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad', 'body_poses_xyz_wxyz', 'time_s')}
    with np.load(folder / 'decisions' / f'{attempt}.npz', allow_pickle=False) as file:
        ticks = [round(float(t) / DT) for t in file['time_s']]
        try:
            plans = file['plan_rad']
        except ValueError:  # Attempts of reinforcement learning keep no plans (an array of None): what was ordered from there on stands for them, as far ahead as a plan goes.
            plans = [at_frames(motion['requested_joint_targets_rad'], tick, 50) for tick in ticks]
        return motion, [(tick, np.asarray(plan, float)) for tick, plan in zip(ticks, plans)]


def failed(folder):
    path = folder / 'attempts.jsonl'
    text = path.read_text() if path.exists() else ''
    rows = [json.loads(line) for line in text[:text.rfind('\n') + 1].splitlines()]  # The last line may be half written.
    return [row for row in rows if row['command'] in LIMITS and not row['success'] and row.get('motion', True)]


def state_of(args, arm, name, seed, rng):
    """``explore``'s states for one attempt."""
    folder, attempt = args.own_attempts, name.split('/')[-1]
    line = next(row for row in failed(folder) if row['attempt'] == attempt)
    recording = commands.load_trajectory(args.data / 'trajectories' / line['trajectory'])
    names, hashes = reserved_piles(args.data)
    names = names | guard_piles(args.data)
    if recording.doc['pile_id'] in names or recording.doc['pile_sha256'] in hashes:
        raise ValueError('a reserved pile')
    motion, taken = files(folder, attempt)
    command, target = recording.command['phrase'], recording.command['target_index']
    if line.get('target', target) != target or line['command'] != command:
        raise ValueError('another piece or command than the recording asks for')
    asked = [recording.command.get('goal_xy'), json.loads((args.data / 'trajectories' / line['trajectory'] / 'trajectory.json').read_bytes())['command'].get('goal_xy')]  # As converted on loading, and as the file has it: some lists of starts for reinforcement learning gave that one.
    if line.get('goal') is not None and min(np.abs(np.asarray(line['goal'], float) - np.asarray(goal, float)).max() for goal in asked) > 1e-6:
        raise ValueError('another goal than the recording asks for')
    told, joints = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float)
    first, ticks = line['outcome']['late_start']['tick'], [tick for tick, _ in taken]
    commands.TRY_S[command], commands.ANSWER_S[command] = LIMITS[command]
    if RANKS:
        chosen = ranked(args, arm, recording, line, motion, ticks, first, seed)
        if not chosen and seed > 1:
            return
    else:
        chosen = moments(arm, motion, ticks, first, target, command, recording.pile.part_bytes[target])
    if RANKS:
        pass
    elif FREE:
        held = next((k for k, name in chosen.items() if name == 'closing' and held_up(arm, told, joints, ticks[k])), None)
        chosen = {} if held is None else before_held(line, ticks, held)
    elif EXTRA and (held := next((k for k, name in chosen.items() if name == 'closing' and held_up(arm, told, joints, ticks[k])), None)) is not None:
        done = {path.name for path in (args.out / 'states').glob('*.json')}
        if sum(commands.state_file(args, f"{folder.name}/{row['attempt']}", seed).name not in done for row in failed(folder)) <= args.processes:  # Nothing waits but what is under way.
            free = [k for k, name in before_held(line, ticks, held).items() if name == 'last free']
            chosen.update({k: 'last free' for k in free if all(abs(ticks[k] - ticks[j]) >= APART for j in chosen if j != held)})
    if AGAIN:  # Only what ran out of time before.
        chosen = {state['decision']: state['moment'] for path in folder.parent.glob(f'before-lift*/states/attempts*-{attempt}-*.json') for state in json.loads(path.read_text())['states'] for row in state['rows']
                  if not row.get('saved') and 'too slow' in str(row.get('left_out') or row.get('why'))}
    if RIGHT and not RANKS:
        if ONLY_RIGHT:  # What has a correction already is left alone.
            kept = [state['decision'] for path in folder.parent.glob(f'before-*/states/attempts*-{attempt}-*.json') for state in json.loads(path.read_text())['states'] if any(row.get('saved') for row in state['rows'])]
            chosen = {}
        chosen.update({k: 'right already' for k in right_already(arm, recording, motion, ticks, first, kept if ONLY_RIGHT else chosen, RIGHT)})
    if not chosen:  # Asked before the episode is made again, which can take minutes.
        args.lost.append(dict(moment='none', why='no moment'))
        return
    made = []

    def replay():
        """The attempt from its start, made only if no kept state will do. The moments come in order, so one episode serves all."""
        if not made:
            trial = PolicyTrial(arm, recording, None, line['late'], dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
            if len(trial.demo.recorder.requested) != first:
                raise RuntimeError('the start is at another tick')
            made.append(trial)
        return made[0]
    for k, moment in sorted(chosen.items()):
        tick, plan = taken[k]
        clock = time.process_time()
        try:
            trial = at_decision(folder, attempt, arm, tick, motion, replay)
        except Exception as error:  # A damaged file of states must not cost the attempt.
            if made:
                raise
            print(f'{attempt}: states not usable, {type(error).__name__}: {error}', flush=True)
            trial = at_decision(folder / 'none', attempt, arm, tick, motion, replay)
        args.spent.append((trial.begun_from, tick, round(time.process_time() - clock, 1)))
        recorder, world = trial.demo.recorder, trial.demo.world
        poses = np.asarray(world.poses(), float)
        scene = planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes)
        pixels, touched = int(planner.WristViewAside(arm, scene).seen(joints[tick], poses)[target]), set(grasping.arm_touches(world))
        up = bool(touched) and held_up(arm, told, joints, tick) and moment not in ('missed', 'stands ready')
        beside = float(np.linalg.norm(arm.site(joints[tick])[:2] - scene.centre(target)[:2]))
        note = dict(moment=moment, command=command, beside_mm=round(beside * 1e3), pixels=pixels // 4, held_up=up, touches=sorted(map(int, touched)), contacts=sorted({(str(link), int(body) - 1) for link, body, *_ in world.current_arm_contacts()}), pieces=len(poses), order_under_mm=round(float((arm.site(joints[tick])[2] - arm.site(told[tick - 1])[2]) * 1e3), 1))
        why = 'too little in view' if pixels < PIXELS and beside < BESIDE and moment not in ('wandering', 'missed', 'elsewhere') else 'has it between the jaws' if grasping.both_jaws_press(recorder) else 'touches nothing' if moment == 'blocked' and not up else 'held up, not used now' if up and not HELD else 'touches something after all' if moment in ('before touching', 'last free') and touched else None
        if why:
            args.lost.append(dict(note, why=why))
            continue
        GOES['now'] = moment == 'stands ready'  # The jaws close right here if the piece is between them; what does not lift it is not kept.
        GOES['up'], GOES['right'] = up, arm.site(joints[tick]) if moment in ('right already', 'stands ready') else None
        state = dict(id=f"{folder.parent.name}-{folder.name.removeprefix('attempts-')}-{attempt}-{k}", recording=line['trajectory'], late=line['late'], tick=tick, policy_from_tick=first, shift_mm=0., seed=seed, weights=line['weights'], moment=moment,
                     decision=int(k), policy=dict(set=folder.name, attempt=attempt, decision=int(k), of=len(taken), success=False, start=line.get('kind'), furthest=line['outcome'].get('furthest')),
                     made=f'own {command}, {moment}' + (', held up' if up else ''), miss=note)
        yield recording, trial, state, np.clip(plan, trial.limits[:, 0], trial.limits[:, 1]), lambda again, off=OTHER_BUILD if trial.begun_from.startswith('kept state') else 0.: advance(again, motion, min(tick + 100, len(told))) <= off


GOES = dict(up=False, right=None, now=False)


class SinkingPlace(command_continuation.Place):
    """A place whose grasp is reached as by ``grasp_continuation.Sinking``."""

    straight_from, heights = grasping.Sinking.straight_from, grasping.Sinking.heights


MAKES = dict(place=SinkingPlace, grasp=grasping.Sinking) if os.environ.get('SINK') else dict(place=command_continuation.Place, grasp=grasping.Early)  # SINK=1: a hand that hovers turns while it goes down.
if os.environ.get('SINK'):  # The same for hands that must not close where they stand (``displaced_hands.at_once``), which are most of those that hover.
    displaced_hands.ComesDown.straight_from, displaced_hands.ComesDown.heights = grasping.Sinking.straight_from, grasping.Sinking.heights


def close_now(command, begin, make):
    """The jaws close where the hand stands, and nothing else is tried."""
    going = make(begin(), GOES['right'], False)
    report = going.run('carry on', [], height=None)
    yield report if report.get('no_plan') or command == 'place' else command_continuation.Going.judged(going, report), going


def hemmed_goings(begin, **state):
    """The usual ways first; where none works, the ladder of looser limits for pieces hemmed in by others."""
    report = dict(success=False)
    for report, going in displaced_hands.at_once('grasp', begin, tries=2, most=3, **state):
        yield report, going
    if not report['success']:
        for report, going in hemmed_try.ladder(begin, going.toward, displaced_hands.ComesDown):
            report = command_continuation.Going.judged(going, report)
            end, _ = hemmed_try.shifts(going)
            report['shift_mm'] = dict(largest=end[:5].round(1).tolist(), median=round(float(np.median(end)), 2), moved=int((end > hemmed_try.MOVED * 1e3).sum()))
            if report['success']:
                gone, report['held'] = hemmed_try.lets_go(going)
                if gone:
                    report.update(success=False, why='lets go of it within two seconds')
            print('ladder', report['hemmed'][:60], report['why'] or 'works', flush=True)
            yield report, going


def goings(command, begin, **state):
    if GOES['right'] is not None:  # To the grasp nearest to the hand, not to where the policy was heading; it may close where it stands.
        make = MAKES['place' if command == 'place' else 'grasp']
        if GOES['now']:
            return close_now(command, begin, make)
        return ((report if report.get('no_plan') or command == 'place' else command_continuation.Going.judged(going, report), going)
                for report, going in grasping.corrections(begin, GOES['right'], 2, False, False, 3, make=make))
    displaced_hands.OFF['now'] = True
    if HEMMED and command == 'grasp' and not GOES['up']:
        return hemmed_goings(begin, **state)
    return displaced_hands.up_first(command, begin) if GOES['up'] else displaced_hands.at_once(command, begin, tries=2, most=3, **state)


def own_work(job):
    args, name, seed = job
    args.lost, args.spent = [], []
    demo_recorder.time = types.SimpleNamespace(perf_counter=time.process_time)
    commands.time = types.SimpleNamespace(time=time.process_time, strftime=time.strftime, sleep=time.sleep)
    write = patient(commands.write_result)
    commands.write_result = lambda path, result: write(path, dict(result, left_moments=args.lost, spent=args.spent))
    commands.load_trajectory = with_engine(patient(functools.partial(commands.load_trajectory, piles=args.data / 'piles', robots=args.data / 'robot')))
    commands.whole_state, command_continuation.goings = state_of, goings
    return commands.work(job)


def count(data, folder):
    demo_recorder.engine(wheels=data / 'engine')
    load = with_engine(functools.partial(commands.load_trajectory, piles=data / 'piles', robots=data / 'robot'))
    arm, found, rows = planner.Arm(str(data / 'robot' / ROBOT)), Counter(), failed(folder)
    for line in rows:
        motion, taken = files(folder, line['attempt'])
        chosen = moments(arm, motion, [t for t, _ in taken], line['outcome']['late_start']['tick'], line['target'], line['command'], load(data / 'trajectories' / line['trajectory']).pile.part_bytes[line['target']])
        found[line['command'], 'attempts'] += 1
        for name in chosen.values() or ['none']:
            found[line['command'], name] += 1
    print(dict(found))


def table(out):
    seconds = Counter()
    for path in (out / 'states').glob('*.json'):  # One file an attempt, or one a moment.
        seconds[path.stem.rpartition('-')[0]] += json.loads(path.read_text()).get('seconds', 0)
    results = [json.loads(path.read_text()) for path in (out / 'states').glob('*.json')]
    rows = [(state, row) for result in results for state in result['states'] for row in state.get('rows', ())]
    print(len(seconds), 'attempts,', len(rows), 'moments,', sum(bool(row.get('saved')) for _, row in rows), 'recordings; process seconds per attempt, mean and 50/90/100%', round(float(np.mean([*seconds.values()] or [0]))), np.percentile([*seconds.values()] or [0], [50, 90, 100]).round().tolist())
    print('errors:', Counter(str(r['error'])[:90] for r in results if 'error' in r).most_common(6))
    print('begun from:', dict(Counter(row[0] for r in results for row in r.get('spent', ()))))
    print('left out:', Counter((m['moment'], m['why']) for r in results for m in r.get('left_moments', ())).most_common())
    for name in sorted({state['made'] for state, _ in rows}):
        some = [row for state, row in rows if state['made'] == name]
        print(f"  {name}: {sum(bool(row.get('saved')) for row in some)} of {len(some)}; answers {dict(Counter(row['kind'] for row in some if row.get('saved')))}; none: {Counter(str(row.get('left_out') or row['why'])[:60] for row in some if not row.get('saved')).most_common(4)}")


def arriving(folder):
    """The names of failed attempts as they come, until the folder is closed."""
    known = set()
    while True:
        closed = (folder / 'CLOSED').exists()  # Asked before reading, so that nothing written before it is missed.
        fresh = [row['attempt'] for row in patient(failed)(folder) if row['attempt'] not in known]
        waiting = False
        for name in fresh:
            try:
                files(folder, name)
            except Exception:  # Still being written.
                waiting = True
                continue
            known.add(name)
            yield f'{folder.name}/{name}'
        if closed and (not waiting or time.time() - (folder / 'CLOSED').stat().st_mtime > 60):
            return
        time.sleep(3)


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
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args(sys.argv[2:])
    args.out.mkdir(parents=True, exist_ok=True)
    listed = args.out / 'jobs.txt'
    names = [f"{args.attempts.name}/{line['attempt']}\n" for line in failed(args.attempts)[:args.first]]
    listed.write_text('-\n' if args.watch else ''.join(names))
    for path in (args.out / 'states').glob('*.json'):
        if of_machine(path):
            path.unlink()
    in_own_process = commands.in_own_process
    waiting, lock = [], threading.Lock()

    def started(job):
        if RANKS:  # Only now that there is room for it, the most urgent job is taken.
            with lock:
                rank, _, name = heapq.heappop(waiting)
            job = job[0], name, rank
        job[0].own_attempts = args.attempts.resolve()
        return in_own_process(job, own_work)
    commands.in_own_process, commands.write_result = started, patient(commands.write_result)

    def tickets(whole, seed):
        for number, name in enumerate(arriving(args.attempts)):
            if not RANKS:
                yield whole, name, seed
                continue
            ranks = [rank for rank in range(1, RANKS + 1) if not (SKIP and (Path(SKIP) / f"{name.replace('/', '-')}-{rank}.json").exists())]
            if ONLY is not None:
                ranks = [rank for rank in ranks if f"{name.split('/')[-1]} {rank}" in ONLY]
            with lock:
                for rank in ranks:
                    heapq.heappush(waiting, (rank, number, name))
            for rank in ranks:
                yield whole, f'ticket-{number}', rank
    if args.watch:
        pool = commands.ThreadPool

        class Watching(pool().__class__):
            def imap_unordered(self, function, jobs, chunksize=1):
                whole, _, seed = jobs[0]
                return super().imap_unordered(function, tickets(whole, seed), chunksize)
        commands.ThreadPool = Watching
    sys.argv = ['continue_commands.py', str(args.data), str(args.out), '--whole', str(listed), '--own-only', '--processes', str(args.processes), *(['--limit', str(args.limit)] if args.limit else [])]
    commands.main()


if __name__ == '__main__':
    main()
