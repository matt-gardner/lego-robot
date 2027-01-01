"""Standing worker of the continuous loop: every failed play becomes answers within minutes, standing hands in between. Form: LOOP/FORMAT.txt.

usage: loop_worker.py run LOOP WORK --not-piles FILE ... [--processes 4] [--seed 201] [--no-mass] [--minutes N]      until LOOP/STOP; goes on where it stopped
       loop_worker.py test LOOP WORK RECORDING_FOLDER ...                       audits copies of finished recordings and hands them over as source "test"
       loop_worker.py add LOOP WORK SET ... --source play|mass                  hands the recordings of closed sets (results/SET) over as answers
       loop_worker.py sheet LOOP WORK [--last 30]                               folders of the newest answers, for sheets_of.py

plays    LOOP/plays/attempts.jsonl, newest first; only failed grasps and places, of allowed piles, at most OLD_S old. What is older is skipped and counted.
         Moments of loop_answers.py: stands wrong, closes empty, aims wrong, after an empty closing; at most two a play. Where there are more, every second play (by a hash of its name) has one of its closings replaced by the moment after it.
         First of all the decision at which the ordered piece comes into view, before any touch.
         A play whose moments give no lesson is asked at others, at most TRIES in all: any at the piece with nothing touched, those just before first; then any on the way there
         Every moment is a job of its own, the first ones of all plays before second ones; a good answer is handed over at once. While plays wait, all processes work on them and the generators beside this worker pause
mass     while no play waits: stand_mass.py, one pile a job, three pieces; then the next seed. Piles that come in later are found by themselves
audit    in the same process, right after each answer: rules of next_set_audit.py; the grasp of a place is measured against the plan it carried out (lesson_list.py). Then ``corrections.refusal`` against the pinned view of the ordinary recordings
answers  LOOP/answered/trajectories by rename, then the line in LOOP/answered.jsonl. At most MOST_A_TASK for a piece of a pile over both lists; mass counts a robot's place (a seed) as its own task
WORK/status.json has all counts, WORK/looked/ATTEMPT.json what was seen in a play and why something was left out.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
import re
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback
import types

import side_scenes as side  # First: sets thread counts before numpy.
import numpy as np

import loop_answers
import lower_ways
import matt_plays
import next_set_audit
import own_attempts
import place_error
import play_answers
import second_piece
import stand_mass
import turned_blind
import twin_rule
from arrival import arrived
from guard import guard_piles
from other_targets import evaluation_piles, reserved_piles
from planner_takeover import Moment, at_decision, keep_correction
from rl_starts import ask_only
from so101 import arm_planner as planner
from so101 import corrections
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.episodes import Slot
from so101.policy_trial import PolicyTrial
from so101.sft_view import SftView, upcoming_piles
from so101.trajectory_data import load_trajectory

DATA = loop_answers.DATA
TASKS_S = 30.
ALL_FAILED = 2  # Answers a task may get beyond MOST_A_TASK where all tries of an RL start failed (coordinator, 1 January).
OLD_S, MOST, MOST_A_TASK, LOST_S, LEAVES = 45 * 60, 2, 4, 1200, 1  # Seconds; answers a play; answers a task; seconds after which a job counts as lost; processes that mass leaves free while the loop plays.
MASS = dict(pieces=60, each=1, fewest=40, right=.25, tries=2, used=[], until=None, like=[])  # One hand a piece, as many different pieces as can be grasped.
NEW_FROM, LIVE = 5001, Path('/mnt/dockyard/lego-robot-data/data/piles')  # Piles from this number on were built for the loop and come first.
PUSHES, PUSHED = 'before it pushes', (.003, .001)  # Metres that a piece moves before the first closing: from the one on it counts, at the other it begins.
TRIES, SPACED, BESIDE = 7, .3, 2  # Moments of one play asked about at most; seconds between two of them; how many of the later ones are asked about at a time.
MOMENT_S, GONE_S, FEW, MOST_GB = 90, 300, 4, 8.  # Processor's seconds for one moment (with the finer grasps half of 88 took under 33, and 17 were not done after 45); seconds after which its job counts as lost; processes at work while no play waits; memory over which no more than FEW jobs are begun.
WRONG, HELD_S = 'wrong piece in the jaws', .3
ADOPT_FROM, LOT = 104, 6  # Mass runs from this seed on are audited and handed over here; recordings a job.
CHANGED, KEPT = (side, side.turning, demo_recorder, grasping, stand_mass), []  # Modules whose names some jobs replace.


def begin():
    place_error.begin(DATA / 'data')
    own_attempts.LIFTED = .010  # The border with the answers after the lift, for ``lift_tick``.
    KEPT[:] = [dict(vars(module)) for module in CHANGED]


def restored():
    for module, names in zip(CHANGED, KEPT):
        vars(module).update(names)


def off_its_plan(folder):
    """Whether the jaws close elsewhere than the answer's own grasp asks for, by the limits of ``lesson_list.py``."""
    entry = json.loads((folder / 'trajectory.json').read_text())['correction']
    last, begin_tick, arm = entry['tries'][-1], entry['decision_tick'], place_error.ARM
    if not last.get('grasp'):
        return True
    with np.load(folder / 'motion.npz') as file:
        phases, joints, told = file['tick_phase'], file['tick_joint_positions_rad'].astype(float), file['requested_joint_targets_rad'].astype(float)
    close = begin_tick + int(np.flatnonzero(arrived(phases, told)[begin_tick:] == 'close')[0])
    hand, plan, reach = arm.site(joints[close]), np.asarray(last['grasp'], float), arm.site(np.asarray(last['grasp_joints'], float))
    return bool(min(np.linalg.norm(hand[:3] - plan[:3]), np.linalg.norm(hand[:3] - reach[:3])) > .004 or np.degrees(grasping.turn_between(hand[3:], plan[3:])) > 10)


def audited(folder):
    """``dict(folder, named, frames, ...)`` of one new recording; an empty ``named`` lets it through."""
    folder = Path(folder)
    try:
        row = next_set_audit.study(dict(folder=str(folder), set='before-lift'))
        named = list(row['named'])
        if json.loads((folder / 'trajectory.json').read_text())['command']['phrase'] == 'place' and 'out of place' in named and not off_its_plan(folder):
            named.remove('out of place')
        if 'right already' in row['made'] and row['start_turn'] > 10:
            named.append('turns though right')
        sight = turned_blind.study(dict(folder=str(folder)))
        if sight.get('closes') is None:
            named.append('never closes')
        elif sight.get('seen150') is None:
            named.append('never in view before the jaws close')  # Nothing in the pictures tells which piece is meant.
        facts, why = twin_rule.twin_of(place_error.ARM, folder)
        twin_rule.keep(folder, facts)
        if why:
            named.append(why)
        if not named and json.loads((folder / 'trajectory.json').read_text())['command']['phrase'] in ('grasp', 'place') and second_piece.verdict(second_piece.study(place_error.ARM, folder, DATA / 'data/piles')) in ('clamped', 'unknown'):
            named.append('holds a second piece')  # One that only rides on the told piece is no fault (coordinator, 1 January).
        if not named and second_piece.brings_another(folder):
            named.append('sets another piece down at the goal too')
        if named == ['long way round']:
            named = lower_or_allowed(folder)
        return dict(folder=str(folder), named=named, frames=dict(seen=sight.get('seen150'), start=sight['start'], closes=sight['closes']), turn_deg=round(row['start_turn'], 1), side_mm=round(row['start_side'], 1))
    except Exception as error:
        return dict(folder=str(folder), named=[f'not measured: {type(error).__name__}'], frames=None, trace=traceback.format_exc()[-600:])


LOWER = DATA / 'work/stand-mass/seed-900'  # Lower answers go the way of the mass runs: audited and handed over like theirs.


def lower_or_allowed(folder):
    """What stays against an answer whose only fault is a long way: nothing if its hand has just closed on nothing and no lower way works. If one does, that one is put where it is audited and handed over in its stead."""
    entry = json.loads((folder / 'trajectory.json').read_text())['correction']
    if entry.get('lower_way'):  # It is the lowest that worked, and was held to the limits of ``lower_ways``.
        return []
    row = lower_ways.one((folder, LOWER / 'all'))
    with (DATA / 'work/lower-ways.jsonl').open('a') as file:
        file.write(json.dumps(row, default=float) + '\n')
    if row['allowed']:
        return []
    if row.get('lower'):
        (LOWER / 'states').mkdir(parents=True, exist_ok=True)
        path = LOWER / 'states' / f"{folder.parent.name}-{folder.name}.json"
        path.with_suffix('.partial').write_text(json.dumps(dict(pile=folder.parent.name, rows=[dict(saved=row['lower'], piece=entry.get('side', {}).get('piece'), result='works')])))
        path.with_suffix('.partial').rename(path)
        return ['long way round, a lower one works']
    return ['long way round']


def audited_out(folder):
    """The same for an answer that first lets go of another piece: such a way goes up and over by its nature, so it is measured by the limits of lesson_list.py."""
    audit = audited(folder)
    if audit['frames'] is None:
        return audit
    entry, arm = json.loads((Path(folder) / 'trajectory.json').read_text())['correction'], place_error.ARM
    named = [rule for rule in audit['named'] if rule in ('through itself', 'behind', 'reserved', 'never closes', 'both twins as far', 'not the short side')]
    if off_its_plan(Path(folder)):
        named.append('off its own plan')
    if audit['side_mm'] < 6 and audit['turn_deg'] < 12:  # To rise and come down again at the same place teaches nothing.
        named.append('stood right already')
    with np.load(Path(folder) / 'motion.npz') as file:
        phases, joints, told = file['tick_phase'], file['tick_joint_positions_rad'].astype(float), file['requested_joint_targets_rad'].astype(float)
    start = entry['decision_tick']
    close = start + int(np.flatnonzero(arrived(phases, told)[start:] == 'close')[0])
    if np.degrees(np.abs(np.diff(told[start:close:10, 4])).sum() - abs(entry['tries'][-1]['grasp_joints'][4] - joints[start, 4])) > 60:
        named.append('turns back')
    shift = entry['hemmed']['shift_mm']
    if shift['largest'][0] > 20 or shift['moved'] > 8:
        named.append('moves the others')
    return dict(audit, named=named)


def wrong_moment(line, taken, until):
    """The first decision at which both jaws have pressed on another piece for ``HELD_S``, or None."""
    rows, since = line['outcome']['touches']['rows'], None
    ticks = [round(float(s) / demo_recorder.DT) for s in taken['time_s']]
    for number, (tick, touched) in enumerate(rows):
        sides = {}
        for part, piece, *_ in touched:
            sides.setdefault(piece, set()).add(part)
        holds = any(piece != line['target'] and len(parts) > 1 for piece, parts in sides.items())
        since = (tick if since is None else since) if holds else None
        end = rows[number + 1][0] if number + 1 < len(rows) else until
        if holds and (k := next((k for k, at in enumerate(ticks) if max(tick, since + HELD_S / demo_recorder.DT) <= at < min(end, until)), None)) is not None:
            return k
    return None


def answer_out(args, arm, folder, line, recording, motion, taken, k):
    """The hand has shut on another piece: let go, rise clear, grasp the told one. As wrong_piece.py makes them, here from the play's own state."""
    tick, target, attempt, place = round(float(taken['time_s'][k]) / demo_recorder.DT), line['target'], line['attempt'], line['command'] == 'place'

    def replay():
        return PolicyTrial(arm, recording, None, line['late'], dict(native_sha256=demo_recorder.ENGINE_SHA256, settings=demo_recorder.ENGINE_SETTINGS))
    trial = at_decision(folder, attempt, arm, tick, motion, replay)
    recorder, start = trial.demo.recorder, motion['tick_joint_positions_rad'][tick].astype(float)
    touched = {int(body) - 1 for _, body, *_ in recorder.world.current_arm_contacts()}
    row, hand = dict(decision=k, moment=WRONG, touches=sorted(touched)), arm.site(start)
    if not touched - {target}:
        return dict(row, result='touches no other piece')
    scene = planner.Scene(trial.demo.scene.parts, np.asarray(trial.demo.world.poses(), float), trial.demo.scene.walls)
    demo_recorder.ATTEMPT_LIMIT = 180.
    tries, going = play_answers.answers(arm, Moment(trial), Slot(), hand, place, 3, True)
    last = tries[-1] if tries else dict(success=False, why='nothing tried')
    if not last['success']:
        return dict(row, result='planner fails: ' + str(last.get('why'))[:60])
    fits, chosen = play_answers.right_at(arm, scene, target, hand, start, going.level), np.asarray(last['grasp'], float)
    off = hand[:3] - chosen[:3]
    row.update(off=dict(beside_mm=round(float(np.linalg.norm(off[:2])) * 1e3, 1), high_mm=round(float(off[2]) * 1e3, 1), roll_deg=round(float(np.degrees(last['grasp_joints'][4] - start[4])), 1)), rose_mm=last.get('rose_mm'))
    label, limits = f'{folder.parent.name}-{attempt}-{k}', trial.limits
    extra = dict(moment='other piece', state_repeats=True, attempt=f'{folder.parent.name}/{attempt}', source_state='attempt', made=f"own {line['command']}, wrong piece", same_state=dict(id=label), play_moment=WRONG, play_success=False,
                 policy=dict(set=folder.parent.name, attempt=attempt, decision=int(k), of=len(taken['time_s']), success=False, start=line.get('kind'), furthest=line['outcome'].get('furthest')),
                 side=dict(id=label, place=WRONG, way='out', off=row['off'], source=line['trajectory'], piece=int(target), own=None, wrong=sorted(touched - {target}), rose_mm=row['rose_mm']), flow='arrived', near_switch=False,
                 hemmed=dict(limits=going.level, firm=False, shift_mm=last['shift_mm'], held=None), right_grasps=[[*np.round(np.r_[site, quat], 5).tolist(), round(float(np.degrees(way)), 1)] for site, quat, way in fits])
    if taken.get('no_plans'):
        extra['policy_plan_rad'] = None
    saved = keep_correction(types.SimpleNamespace(data=DATA / 'data', corrections=args.work / 'made'), dict(name=label, recording=line['trajectory'], late=line['late'], weights=line['weights'], motion=str(folder / 'motion' / f'{attempt}.npz')), recording,
                            dict(decision=int(k), tick=tick, tries=tries, kind=last['kind']), going, np.clip(taken['plan_rad'][k].astype(float), limits[:, 0], limits[:, 1]), line['outcome']['late_start']['tick'], None if place else target, extra)
    return dict(row, result='works', kind=last['kind'], saved=saved)


def moments(arm, line, recording, motion, taken):
    """``([(decision, name, right grasps, after an empty closing)], what was seen)``, at most ``MOST``."""
    found, seen = [], []
    for after in (False, True):
        loop_answers.AFTER = after
        some, notes = loop_answers.look(arm, line, recording, motion, taken)
        found += [(*row, after) for row in some]
        seen += notes
    time_of, chosen = lambda row: float(taken['time_s'][row[0]]), []
    if int(hashlib.sha256(line['attempt'].encode()).hexdigest(), 16) % 2:  # First the first moment, then one after a closing.
        found.sort(key=lambda row: (row[0] != min(found)[0], not row[3], row[0]) if found else 0)
    for row in found:
        if len(chosen) < MOST and row[2] and all(abs(time_of(row) - time_of(other)) >= loop_answers.APART for other in chosen):
            chosen.append(row)
    return sorted(chosen, key=lambda row: row[0]), seen


class TooLong(BaseException):
    """A moment took more than ``MOMENT_S`` of processor time."""


def too_long(*_):
    raise TooLong


def ask(args, line, row):
    """One moment of a play, in a job of its own: the planner's answer, audited. ``row``: (decision, name, right grasps or None, after an empty closing)"""
    folder, (k, name, fits, after) = args.loop / 'plays', row
    signal.signal(signal.SIGPROF, too_long)
    signal.setitimer(signal.ITIMER_PROF, MOMENT_S)
    try:
        arm, recording, motion, taken = loop_answers.opened(folder, line)
        if name == WRONG:
            row = answer_out(args, arm, folder, line, recording, motion, taken, k)
        else:
            if fits is None:
                tick = round(float(taken['time_s'][k]) / demo_recorder.DT)
                frame = min(len(motion['time_s']) - 1, int(np.searchsorted(motion['time_s'], tick * demo_recorder.DT - 1e-6)))
                joints = motion['tick_joint_positions_rad'][tick].astype(float)
                fits = loop_answers.fitting(arm, planner.Scene(recording.pile.part_bytes, motion['body_poses_xyz_wxyz'][frame].astype(float), recording.static_boxes), line['target'], arm.site(joints), joints)
            if fits:
                loop_answers.AFTER = after
                row = loop_answers.answer(types.SimpleNamespace(out=args.work / 'made'), arm, folder, line, recording, motion, taken, k, name, fits)
            else:
                row = dict(decision=k, moment=name, result='no grasp fits')
        signal.setitimer(signal.ITIMER_PROF, 0)
    except TooLong:
        row = dict(decision=k, moment=name, result=f'over {MOMENT_S} s')
    except Exception as error:
        row = dict(decision=k, moment=name, result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()[-600:])
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
    if row.get('saved'):
        row['audit'] = (audited_out if name == WRONG else audited)(row['saved'])
    return row


def before_push(line, motion, taken):
    """The decisions before the hand first pushes a piece, if it does so before its jaws first close; the last of them first. In 50 of 67 failed plays something had moved 3 mm by then, the ordered piece most often.

    Later moments show a pile that is already disturbed, often with the piece wedged among others. Only from here can be shown how not to push."""
    times, told = motion['time_s'], motion['requested_joint_targets_rad'][:, 5]
    first = float(taken['time_s'][0])
    begins = np.flatnonzero((told[1:] < grasping.SHUT) & (told[:-1] >= grasping.SHUT)) * demo_recorder.DT
    end = next((s for s in begins if s > first), times[-1])
    frames = np.flatnonzero((times >= first) & (times <= end))
    if not len(frames):
        return []
    middles = motion['body_poses_xyz_wxyz'][frames, :, :3].astype(float)
    moved = np.linalg.norm(middles - middles[0], axis=2).max(1)
    if moved.max() < PUSHED[0]:
        return []
    begins = times[frames[int(np.argmax(moved > PUSHED[1]))]]
    return [k for k in loop_answers.look.free if first < float(taken['time_s'][k]) < begins - .02][::-1]


def first_seen(arm, line, recording, motion, taken):
    """The first decision at which the camera sees the ordered piece, before the hand touches anything or closes its jaws, or None: where the first aim is decided.

    In 37 of 50 failed plays there was one; asked for were only 10 of them (31 Dec)."""
    joints, poses, times = (motion[key].astype(float) for key in ('tick_joint_positions_rad', 'body_poses_xyz_wxyz', 'time_s'))
    told = motion['requested_joint_targets_rad'][:, 5]
    ticks = [round(float(s) / demo_recorder.DT) for s in taken['time_s']]
    touched = next((tick for tick, touches in line['outcome']['touches']['rows'] if touches), len(joints))
    closes = np.flatnonzero((told[1:] < grasping.SHUT) & (told[:-1] >= grasping.SHUT)) + 1
    until = min([touched, *closes[closes > ticks[0]][:1]])
    for k in loop_answers.look.free:
        if ticks[k] >= until:
            return None
        body = poses[min(len(poses) - 1, int(np.searchsorted(times, ticks[k] * demo_recorder.DT - 1e-6)))]
        scene = planner.Scene(recording.pile.part_bytes, body, recording.static_boxes)
        if side.turning.in_view(arm, scene, line['target'], joints[ticks[k]], scene.poses)[0] >= loop_answers.PIXELS:
            return k
    return None


def begun_with(first, k, name, apart):
    """The moments to ask about at once with decision ``k`` before all others, and without those nearer to it than ``SPACED``. ``apart``: seconds between two decisions."""
    return [(k, name, None, False), *(row for row in first if apart(row[0], k) >= SPACED)]


def looked_at(args, line):
    """``dict(first, more, seen)`` of a play: the moments to ask about at once, and those for a play that gets no lesson from them, in this order."""
    arm, recording, motion, taken = loop_answers.opened(args.loop / 'plays', line)
    chosen, seen = moments(arm, line, recording, motion, taken)
    near, free, time_of = loop_answers.look.near, loop_answers.look.free, lambda k: float(taken['time_s'][k])
    wrong = wrong_moment(line, taken, own_attempts.lift_tick(motion, recording.pile.part_bytes[line['target']], line['target']) or len(motion['tick_joint_positions_rad']))
    first = chosen
    if wrong is not None:  # After the others: it takes longest and seldom gives a lesson (3 of 19 plays, later none of 7).
        first = [*chosen, (wrong, WRONG, None, False)]
    early, apart = before_push(line, motion, taken)[:2], lambda k, other: abs(time_of(k) - time_of(other))
    if early:
        first = begun_with(first, early[0], PUSHES, apart)
    if (k := first_seen(arm, line, recording, motion, taken)) is not None:
        first = begun_with(first, k, 'at the piece' if k in near else 'on the way', apart)
    early = [k for k in early[1:] if all(k != row[0] for row in first)]
    tried, more = [k for k, *_ in first], [(k, PUSHES, None, False) for k in early]
    tried += early
    for some, name in ((near, 'at the piece'), (free, 'on the way')):  # First those just before the ones that got no answer, then the last ones.
        middle = time_of(tried[0]) if tried else time_of(some[-1]) if some else 0.
        for k in sorted(some, key=lambda k: (time_of(k) > middle, abs(time_of(k) - middle))):
            if len(tried) < TRIES and all(abs(time_of(k) - time_of(other)) >= SPACED for other in tried):
                tried.append(k)
                more.append((k, name, None, False))
    return dict(first=first, more=more, seen=seen)


class Open:
    """A failed play under way: which moments wait, which are out, what came back."""

    def __init__(self, line, now):
        self.line, self.came, self.played, self.looked, self.out, self.rows, self.given, self.first_given, self.first, self.more, self.seen, self.seconds = line, now, seconds_of(line['played_at']), False, 0, [], 0, None, [], [], [], 0.

    def next(self):
        """``(rank, what, moment)`` of the next job, or None. A play without any answer comes before a second answer to another."""
        if not self.looked:
            return None if self.out else (0, 'look', None)
        if self.first and self.given < MOST:
            return (1 if not self.given and not self.out else 3, 'ask', self.first[0])
        if self.more and not self.given and self.out < BESIDE:
            return 2, 'ask', self.more[0]
        return None

    def done(self):
        return self.looked and not self.out and self.next() is None


KEEP_ON, BEHIND, FIRST_BY, ROOM_GB, LOAD_LIMIT = 2, 10, 45., 8.8, Path('/tmp/planner/LOAD-LIMIT.txt')  # Generators that go on while plays wait, and their nice value; seconds to the first answer in the middle, and GB in use, above which they pause too; where a pause for all is told.


class Others:
    """The generators beside this worker (standing hands, moved robot). They pause while failed plays wait, but for a few, and go on afterwards; their memory stays."""

    def __init__(self):
        self.paused = self.late = False
        self.let(True)

    @staticmethod
    def workers():
        rows = {}
        for path in Path('/proc').glob('[0-9]*'):
            try:
                rows[int(path.name)] = int((path / 'stat').read_text().rpartition(')')[2].split()[1]), (path / 'cmdline').read_bytes()
            except (OSError, ValueError):
                pass
        mothers = {pid for pid, (_, words) in rows.items() if words.split(b'\0')[1:2] and words.split(b'\0')[1].endswith((b'/stand_mass.py', b'/elsewhere.py', b'/wrong_piece.py'))}
        return [pid for pid, (mother, words) in rows.items() if mother in mothers and b'spawn_main' in words]

    def let(self, go, keep=0):
        """``keep``: so many of the set makers go on all the same, behind everything else; the oldest, so that those begun first also end."""
        workers = sorted(self.workers())
        for number, pid in enumerate(workers):  # Also those that were begun since.
            try:
                if not go and number < keep and os.getpriority(os.PRIO_PROCESS, pid) < BEHIND:
                    os.setpriority(os.PRIO_PROCESS, pid, BEHIND)
                os.kill(pid, signal.SIGCONT if go or number < keep else signal.SIGSTOP)
            except OSError:
                pass
        self.paused = not go

    def keep(self, firsts):
        """How many may go on while plays wait (coordinator, 1 January): none once the first answers come too late, for good, and none while memory is short or all are told to pause."""
        last = firsts[-30:]
        if len(last) >= 10 and np.median(last) > FIRST_BY and not self.late:
            self.late = True
            print(time.strftime('%T', time.gmtime()), f'set makers pause again with every play: first answers after {np.median(last):.0f} s', flush=True)
        told = ([line for line in LOAD_LIMIT.read_text().splitlines() if 'SWAP' in line or 'HOLD' in line] or ['over'])[-1] if LOAD_LIMIT.exists() else 'over'
        return 0 if self.late or memory_gb() > ROOM_GB or 'over' not in told else KEEP_ON


def memory_gb():
    return int(Path('/sys/fs/cgroup/memory.current').read_text()) / 1e9


class Tail:
    """The whole lines that a growing file has got since the last look."""

    def __init__(self, path):
        self.path, self.at = path, 0

    def new(self):
        if not self.path.exists() or self.path.stat().st_size <= self.at:
            return []
        with self.path.open('rb') as file:
            file.seek(self.at)
            body = file.read().rpartition(b'\n')[0]
        self.at += len(body) + 1 if body else 0
        return [json.loads(line) for line in body.splitlines() if line.strip()]


def job(asked):
    args, what, thing = asked
    began, rows, seen = time.time(), [], []
    restored()
    try:
        if what == 'look':
            rows = looked_at(args, thing)
        elif what == 'ask':
            rows = [ask(args, *thing)]
        elif what in ('mass', 'like'):
            name, seed, more = thing
            out = args.work / ('mass' if what == 'mass' else f'like/{seed}')
            seed = seed if what == 'mass' else int(hashlib.sha256(seed.encode()).hexdigest(), 16) % 10 ** 6
            stand_mass.one_pile((types.SimpleNamespace(data=DATA / 'data', out=out, corrections=out / 'all', seed=seed, flow='arrived', near=True, three=True, two=False, small=False, alone=False, sinking=True, hands_three=True, evaluation=False, panel=None, **dict(MASS, **more)), name))
            restored()
            rows = json.loads((out / 'states' / f'{name}-{seed}.json').read_text())['rows']
            for row in rows:
                if row.get('saved'):
                    row['audit'] = audited(row['saved'])
        elif what == 'adopt':
            rows = [dict(moment=None, result='works', saved=str(folder), audit=audited(folder)) for folder in thing[1]]
        elif what == 'matt':
            play, doc, moments = thing
            for folder in matt_plays.own_answers(doc, moments, args.work / 'matt' / play):
                audit = audited(folder)
                hemmed = json.loads((Path(folder) / 'trajectory.json').read_text())['correction']['hemmed']['limits']['by'] > .002
                rows.append(dict(moment=None, result='works', saved=str(folder), audit=audited_out(folder) if hemmed or 'wrong piece' in json.loads((Path(folder) / 'trajectory.json').read_text())['correction']['play_moment'] else audit))
        else:
            rows = [dict(moment=None, result='works', saved=str(thing), audit=audited(thing))]
    except Exception as error:
        rows = [dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()[-800:])]
    return what, thing, rows, round(time.time() - began, 1)


def lines(path):
    """The whole lines of a growing file."""
    return [json.loads(line) for line in path.read_text().rpartition('\n')[0].splitlines() if line.strip()] if path.exists() else []


def seconds_of(stamp):
    if isinstance(stamp, (int, float)):
        return float(stamp)
    when = datetime.fromisoformat(str(stamp).replace('Z', '+00:00'))
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()


def from_rl(attempt):
    """Whether this play is one of the RL trial's, of which only starts that failed in all tries come here."""
    return bool(re.match(r'u\d+-', attempt or ''))


class Desk:
    """Hands finished answers over and keeps the counts."""

    def __init__(self, args):
        self.args, self.loop, self.work = args, args.loop, args.work
        base = DATA / 'data/sft'
        self.main = SftView(base / 'revisions' / json.loads((base / 'CURRENT.json').read_text())['revision'])
        self.waiting = set(upcoming_piles(self.main.root.parents[1]).values())
        self.out = self.loop / 'answered'
        for folder in (self.out / 'trajectories', self.work / 'looked', self.work / 'left-out', self.work / 'made', self.work / 'mass/states', self.work / 'mass/all/trajectories', self.work / 'test'):
            folder.mkdir(parents=True, exist_ok=True)
        for folder in (self.out, self.work / 'made', self.work / 'mass/all', self.work / 'test'):
            for name in ('piles', 'robot', '.rust-pile-flat-index.json'):
                if not (folder / name).is_symlink():
                    (folder / name).symlink_to(os.path.relpath(DATA / 'data' / name, folder))
        self.counts, self.waits, self.firsts = Counter(), [], []
        self.open_tasks, self.asked = set(), 0.
        self.tasks, self.held_read = Counter(line.get('task') for line in lines(self.loop / 'answered.jsonl')), 0

    def held(self):
        """The other list's answers count towards the same tasks."""
        rows = lines(self.loop / 'answered-held.jsonl')
        for row in rows[self.held_read:]:
            if row.get('task') or row.get('target') is not None:
                self.tasks[row.get('task') or f"{row['trajectory'].split('/')[0]}/{row['target']}"] += 1
        self.held_read = len(rows)

    def unplayed(self):
        """``{(pile, piece)}`` of the loop's tasks without a play. Asked at the hand-over: a list may have come out since the maker read them. Read anew every ``TASKS_S``."""
        if time.time() - self.asked > TASKS_S:
            played = {(line['trajectory'].split('/')[0], line['target']) for line in lines(self.loop / 'plays/attempts.jsonl')}
            tasks = {(row['trajectory'].split('/')[0], int(row['target'])) for path in (self.loop / 'tasks').glob('*.json') for row in json.loads(path.read_text())}
            self.open_tasks, self.asked = tasks - played, time.time()
        return self.open_tasks

    def give(self, row, source, attempt, played):
        """One answer: over to training, or into the left-out list."""
        saved, audit = Path(row['saved']), row['audit']
        doc = json.loads((saved / 'trajectory.json').read_text())
        entry, name = doc['correction'], f'{saved.parent.name}/{saved.name}'
        kind = row.get('moment') or entry.get('play_moment') or entry.get('made')
        task = f"{doc['pile_id']}/{doc['command']['target_index']}" + (f"/{(re.search('-stand([0-9]+)-', doc['recording_id']) or [0, self.args.now_seed])[1]}" if source == 'mass' else '')
        why = ', '.join(audit['named'])
        if not why and doc['pile_id'] in matt_plays.test_piles():
            why = "test pile of Matt's plays"
        most = MOST_A_TASK + (ALL_FAILED if from_rl(attempt) else 0)
        if not why and self.tasks[task] >= most:
            why = 'enough for this task'
        if not why and source == 'mass' and (doc['pile_id'], doc['command']['target_index']) in self.unplayed():
            why = 'a task that is not played yet'
        if not why:
            why = corrections.refusal(load_trajectory(saved, piles=DATA / 'data/piles', robots=DATA / 'data/robot').validate(), self.main, self.waiting)
        there = self.out / 'trajectories' / name
        if not why and there.exists():
            why = 'there already'
        if why:
            self.counts[f'{source}, left out: {why[:60]}'] += 1
            with (self.work / 'left-out.jsonl').open('a') as file:
                file.write(json.dumps(dict(trajectory=name, folder=str(saved), source=source, kind=kind, why=why, from_attempt=attempt, trace=audit.get('trace'))) + '\n')
            return False
        there.parent.mkdir(exist_ok=True)
        os.rename(saved, there)
        line = dict(trajectory=name, command=doc['command']['phrase'], kind=kind, source=source, from_attempt=attempt, made_at=time.time(), task=task, target=doc['command']['target_index'], recording_id=doc['recording_id'], recording_sha256=doc['recording_sha256'], frames=audit['frames'], turn_deg=audit['turn_deg'], side_mm=audit['side_mm'], played_at=played, **row.get('more', {}))
        if entry.get('peeled'):  # From a pile from which pieces were laid aside; training counts these apart.
            line['peeled'] = True
        if from_rl(attempt):
            line.update(from_rl=True, beyond_the_usual=self.tasks[task] >= MOST_A_TASK)
        with (self.loop / 'answered.jsonl').open('a') as file:
            file.write(json.dumps(line) + '\n')
        self.tasks[task] += 1
        self.counts[f'{source}, handed over: {kind}'] += 1
        if played is not None:
            self.waits = (self.waits + [time.time() - played])[-200:]
        return True

    def status(self, **more):
        waits = [round(float(v) / 60, 1) for v in np.percentile(self.waits, [10, 50, 90])] if self.waits else None
        path = self.work / 'status.json'
        path.with_suffix('.partial').write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(timespec='seconds'), minutes_from_play_to_answer_10_50_90=waits, seconds_to_first_answer_of_a_play_50_90_most=[round(float(v)) for v in np.percentile(self.firsts, [50, 90, 100])] if self.firsts else None, counts=dict(self.counts.most_common()), **more), indent=1))
        path.with_suffix('.partial').rename(path)


def fetch_piles():
    """New piles that were published on the live site, copied beside the older ones; the site itself is only read."""
    there = DATA / 'data/piles'
    for path in LIVE.glob('pile_[5-9]*/pile.json'):
        name = path.parent.name
        if int(name.split('_')[1]) >= NEW_FROM and not (there / name).exists():
            partial = there / f'.{name}.partial'
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(path.parent, partial, copy_function=shutil.copyfile)
            partial.rename(there / name)


def mass_piles(barred, hashes, seed, known):
    """Allowed piles in this seed's order, new ones too; sizes in ``known`` are read once."""
    fetch_piles()
    for path in (DATA / 'data/piles').glob('pile_*/pile.json'):
        name = path.parent.name
        if name not in known:
            known[name] = None if name in barred or ask_only(name) else len(json.loads(path.read_text())['plan'])
            if known[name] and (not MASS['fewest'] <= known[name] <= 170 or stand_mass.planner_sha(path) in hashes):
                known[name] = None
    return sorted((name for name, size in known.items() if size), key=lambda name: (int(name.split('_')[1]) < NEW_FROM, hashlib.sha256(f'{seed} {name}'.encode()).hexdigest()))


def adoptable(barred, taken):
    """Finished recordings of the mass runs that nobody has handed over yet, in lots of ``LOT``; ``taken`` grows."""
    lots = []
    for folder in sorted((DATA / 'work/stand-mass').glob('seed-*')):
        if int(folder.name[5:]) < ADOPT_FROM:
            continue
        for path in (folder / 'states').glob('*.json'):
            if path in taken or time.time() - path.stat().st_mtime < 5:
                continue
            taken.add(path)
            if path.name.split('-')[0] not in barred:
                lots += [Path(row['saved']) for row in json.loads(path.read_text())['rows'] if row.get('saved')]
    lots = [folder for folder in lots if folder.name not in taken and folder.exists()]
    return [lots[k:k + LOT] for k in range(0, len(lots), LOT)]


def handed_before(args):
    """Names of recordings that are in a set, were handed over, or were left out."""
    names = {path.parent.name for path in (DATA / 'other-commands').glob('stand-mass-*/before-lift/trajectories/*/*/trajectory.json')}
    return names | {row['trajectory'].split('/')[1] for path in (args.loop / 'answered.jsonl', args.work / 'left-out.jsonl') for row in lines(path)}


def run(args):
    desk = Desk(args)
    names, hashes = reserved_piles(DATA / 'data')
    barred = names | evaluation_piles(DATA / 'data') | guard_piles(DATA / 'data') | set(json.loads((DATA / 'other-commands/dagger-7/barred-piles.json').read_text())['barred']) | set().union(*(path.read_text().split() for path in args.not_piles))
    asked = {path.stem for path in (args.work / 'looked').glob('*.json')}
    known, order, looked, last_read, spoken, ends = {}, [], 0., 0., 0., time.time() + 60 * args.minutes if args.minutes else None
    out, plays, matt, lots, taken, last_look, tail, others, last_tail = {}, {}, matt_plays.Plays(args.work), [], handed_before(args), 0., Tail(args.loop / 'plays/attempts.jsonl'), Others(), 0.
    with multiprocessing.get_context('spawn').Pool(args.processes, begin, maxtasksperchild=12) as pool:
        while True:
            now, stopping = time.time(), (args.loop / 'STOP').exists()
            stopping = stopping or bool(ends and now > ends)
            if now - last_read > 5:
                last_read = now
                barred |= matt_plays.test_piles()
                matt.look()
                if not lots and not plays and now - last_look > 30 and args.loop == DATA / 'loop':  # A trial must not take them.
                    last_look, lots = now, adoptable(barred, taken)
                desk.held()
            if now - last_tail > 1:
                last_tail = now
                for line in tail.new():
                    if line['attempt'] in asked:
                        continue
                    asked.add(line['attempt'])
                    if line['command'] not in ('grasp', 'place'):
                        desk.counts['play, another command'] += 1
                    elif line['success']:
                        desk.counts['play, succeeded'] += 1
                    elif line['pile'] in barred or ask_only(line['pile']) or not line.get('motion', True):
                        desk.counts['play, not to be taught'] += 1
                    elif line.get('engine_sha256', demo_recorder.ENGINE_SHA256) != demo_recorder.ENGINE_SHA256:
                        desk.counts[f"play, skipped, engine {line['engine_sha256'][:12]}"] += 1  # Its states do not repeat in this build.
                    elif now - seconds_of(line['played_at']) > OLD_S:
                        desk.counts['play, skipped, too old'] += 1
                    else:
                        plays[line['attempt']] = Open(line, now)
                if bool(plays) != others.paused or plays:
                    others.let(not plays, others.keep(desk.firsts))
            for key, (began, answer) in list(out.items()):
                if answer.ready():
                    del out[key]
                    what, thing, rows, seconds = answer.get()
                    desk.counts[f'{what}, jobs'] += 1
                    desk.counts[f'{what}, seconds'] += round(seconds)
                    play = plays.get(key[1]) if what in ('look', 'ask') else None
                    if play:
                        play.out -= 1
                        play.seconds += seconds
                    if what == 'look':
                        play.looked = True
                        if isinstance(rows, dict):
                            play.first, play.more, play.seen = rows['first'], rows['more'], rows['seen']
                        else:
                            play.rows += rows
                        continue
                    given, names_given, left = 0, [], Counter()
                    for row in rows:
                        if row.get('saved'):
                            try:
                                source = dict(like='mass', adopt='mass', matt='play', ask='play').get(what, what)
                                over = desk.give(row, source, f'matt/{thing[0]}' if what == 'matt' else key[1] if play else None, play.played if play else None)
                                given += over
                                if over:
                                    names_given.append('/'.join(Path(row['saved']).parts[-2:]))
                                else:
                                    left[', '.join(row['audit']['named']) or 'refused or enough of this task'] += 1
                            except Exception as error:
                                desk.counts[f'{what}, not handed over: {type(error).__name__}: {error}'[:120]] += 1
                        else:
                            left[row['result'][:50]] += 1
                            desk.counts[f"{what}, none: {row['result'][:50]}"] += 1
                    if play:
                        play.rows += [dict(row, seconds=seconds) for row in rows]
                        play.given += given
                        if given and play.first_given is None:
                            play.first_given = time.time()
                    if what in ('matt', 'like'):
                        name = thing[0] if what == 'matt' else thing[1]
                        if matt.back(what, name, names_given, left):
                            print(datetime.now(timezone.utc).strftime('%H:%M:%S'), "Matt's play", name, 'done', flush=True)
                elif now - began > (GONE_S if key[0] in ('look', 'ask') else LOST_S):
                    del out[key]
                    desk.counts['jobs lost'] += 1
                    if key[0] in ('matt', 'like'):
                        matt.back(key[0], key[1], [], {'job lost': 1})
                    elif key[0] in ('look', 'ask') and (play := plays.get(key[1])):
                        play.out, play.looked = play.out - 1, True
                        play.rows.append(dict(result='job lost'))
            for name, play in list(plays.items()):
                if play.done():
                    del plays[name]
                    desk.counts['play, answered' if play.given else 'play, no moment found' if not play.rows else 'play, moment but no answer'] += 1
                    after = None if play.first_given is None else round(play.first_given - play.played)
                    if after is not None:
                        desk.firsts = (desk.firsts + [after])[-200:]
                    (args.work / 'looked' / f'{name}.json').write_text(json.dumps(dict(attempt=name, rows=play.rows, seen=play.seen, seconds=round(play.seconds, 1), played=play.played, came=play.came, first_answer_s=after, done_s=round(time.time() - play.played)), default=float, indent=1))
                    print(datetime.now(timezone.utc).strftime('%H:%M:%S'), name, play.line['command'], [(row.get('moment'), row['result'][:50], (row.get('audit') or {}).get('named'), row.get('seconds')) for row in play.rows], 'handed over', play.given, f'first answer {after} s after the play, line came after {play.came - play.played:.0f} s, all done after {time.time() - play.played:.0f} s', flush=True)
            if stopping and not out:
                break
            busy = Counter(key[0] for key in out)
            while not stopping and len(out) < args.processes:
                if len(out) >= FEW and memory_gb() > MOST_GB:
                    break
                if waits := sorted(((asked_for[0], -play.played, name, asked_for) for name, play in plays.items() if (asked_for := play.next())), key=lambda row: row[:3]):
                    _, _, name, (_, what, moment) = waits[0]
                    play = plays[name]
                    play.out += 1
                    if what == 'ask':
                        (play.first if play.first else play.more).pop(0)
                    out[what, name, None if moment is None else moment[0]] = time.time(), pool.apply_async(job, ((args, what, play.line if what == 'look' else (play.line, moment)),))
                    continue
                if plays or len(out) >= FEW:
                    break
                if matt.waiting() and (asked_for := matt.next(mass_piles(barred, hashes, 0, known))):
                    what, name, more = asked_for
                    if what == 'matt':
                        out[what, name] = time.time(), pool.apply_async(job, ((args, what, (name, matt.open[name]['doc'], more)),))
                    else:
                        folder = args.work / 'like' / name
                        for part in ('states', 'all/trajectories'):
                            (folder / part).mkdir(parents=True, exist_ok=True)
                        for link in ('piles', 'robot', '.rust-pile-flat-index.json'):
                            if not (folder / 'all' / link).is_symlink():
                                (folder / 'all' / link).symlink_to(DATA / 'data' / link)
                        out[what, name, more] = time.time(), pool.apply_async(job, ((args, what, (more, name, dict(like=matt.open[name]['like'], pieces=2))),))
                    continue
                if lots:
                    lot = lots.pop(0)
                    out['adopt', lot[0].name] = time.time(), pool.apply_async(job, ((args, 'adopt', (lot[0].name, lot)),))
                    continue
                if args.no_mass or busy['mass'] >= FEW:
                    break
                if not order:
                    order = [name for name in mass_piles(barred, hashes, args.seed, known) if not (args.work / 'mass/states' / f'{name}-{args.seed}.json').exists()]
                    if not order:
                        args.seed += 1
                        continue
                    args.now_seed = args.seed
                    order = order[:40]  # Asked again soon, so new piles come in.
                name = order.pop(0)
                if ('mass', name) in out:
                    continue
                out['mass', name] = time.time(), pool.apply_async(job, ((args, 'mass', (name, args.seed, {})),))
                busy['mass'] += 1
            if now - spoken > 15:
                spoken = now
                desk.status(waiting=len(plays), running=[' '.join(map(str, key)) for key in out], seed=args.seed, stopping=stopping, others_paused=others.paused)
            time.sleep(.1)
    others.let(True)
    desk.status(waiting=len(plays), running=[], seed=args.seed, stopping=True)
    print('ends', dict(desk.counts), flush=True)


def test(args):
    desk = Desk(args)
    begin()
    for folder in args.folders:
        copy = args.work / 'test/trajectories' / folder.parent.name / folder.name
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(folder, copy)
        for row in job((args, 'test', copy))[2]:
            print(folder.name, row['result'], row.get('audit'), 'handed over', desk.give(row, 'test', None, None), flush=True)
    print(dict(desk.counts))


def add(args):
    """The recordings of closed sets, copied over as answers; the sets stay as they are."""
    desk = Desk(args)
    there, known = desk.out / 'trajectories', {line['trajectory'] for line in lines(args.loop / 'answered.jsonl')}
    for name in map(str, args.folders):
        results = DATA / 'results' / name
        assert (results / 'CLOSED').exists(), name
        use, frames, where, given = (results / 'use.txt').read_text().split(), json.loads((results / 'frames.json').read_text()), {row['id']: row for row in lines(results / 'rows.jsonl')}, 0
        assert not (missing := [key for key in use if key not in frames]), missing
        for key in use:
            row = where[key]
            folder, doc = Path(row['folder']), json.loads((Path(row['folder']) / 'trajectory.json').read_text())
            entry, trajectory = doc['correction'], f"{doc['pile_id']}/{doc['trajectory_id']}"
            assert doc['recording_id'] == key and doc['recording_sha256'] == row['sha256']
            if trajectory in known:
                continue
            if why := corrections.refusal(load_trajectory(folder, piles=DATA / 'data/piles', robots=DATA / 'data/robot').validate(), desk.main, desk.waiting):
                print(key, 'left out:', why)
                continue
            partial = desk.work / 'test' / f'{folder.name}.partial'
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(folder, partial)
            (there / doc['pile_id']).mkdir(exist_ok=True)
            os.rename(partial, there / trajectory)
            policy, target = entry.get('policy') or {}, doc['command']['target_index']
            line = dict(trajectory=trajectory, command=doc['command']['phrase'], kind=entry.get('play_moment') or entry['made'], source=args.source, from_attempt=policy.get('attempt'), made_at=time.time(), task=f"{doc['pile_id']}/{target}" + (f'/{name}' if args.source == 'mass' else ''), target=target,
                        recording_id=key, recording_sha256=doc['recording_sha256'], frames={part: frames[key][part] for part in ('seen', 'start', 'closes')}, turn_deg=round(row['start_turn'], 1), side_mm=round(row['start_side'], 1), played_at=None, from_set=name)
            with (args.loop / 'answered.jsonl').open('a') as file:
                file.write(json.dumps(line) + '\n')
            known.add(trajectory)
            given += 1
        print(name, args.source, given, 'of', len(use), 'handed over', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=('run', 'test', 'sheet', 'add'))
    parser.add_argument('--source', choices=('play', 'mass'), default='play', help='for add')
    parser.add_argument('loop', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('folders', type=Path, nargs='*')
    parser.add_argument('--not-piles', type=Path, nargs='+', default=[])
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=201)
    parser.add_argument('--no-mass', action='store_true')
    parser.add_argument('--minutes', type=float, help='ends after so long, for a trial')
    parser.add_argument('--last', type=int, default=30)
    args = parser.parse_args()
    args.now_seed = args.seed
    if args.what == 'sheet':
        print(*(args.loop / 'answered/trajectories' / row['trajectory'] for row in lines(args.loop / 'answered.jsonl')[-args.last:]))
    elif args.what == 'add':
        add(args)
    elif args.what == 'test':
        test(args)
    else:
        if not args.not_piles:
            sys.exit('--not-piles is needed')
        run(args)


if __name__ == '__main__':
    main()
