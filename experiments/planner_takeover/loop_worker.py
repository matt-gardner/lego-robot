"""Standing worker of the continuous loop: every failed play becomes answers within minutes, standing hands in between. Form: LOOP/FORMAT.txt.

usage: loop_worker.py run LOOP WORK --not-piles FILE ... [--processes 4] [--seed 201] [--no-mass] [--minutes N]      until LOOP/STOP; goes on where it stopped
       loop_worker.py test LOOP WORK RECORDING_FOLDER ...                       audits copies of finished recordings and hands them over as source "test"
       loop_worker.py add LOOP WORK SET ... --source play|mass                  hands the recordings of closed sets (results/SET) over as answers
       loop_worker.py sheet LOOP WORK [--last 30]                               folders of the newest answers, for sheets_of.py

plays    LOOP/plays/attempts.jsonl, newest first; only failed grasps and places, of allowed piles, at most OLD_S old. What is older is skipped and counted.
         Moments of loop_answers.py: stands wrong, closes empty, aims wrong, after an empty closing; at most two a play. Where there are more, every second play (by a hash of its name) has one of its closings replaced by the moment after it.
         A play whose moments give no lesson is asked at others, at most TRIES in all: any at the piece with nothing touched, those just before first; then any on the way there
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
import sys
import time
import traceback
import types

import side_scenes as side  # First: sets thread counts before numpy.
import numpy as np

import loop_answers
import matt_plays
import next_set_audit
import own_attempts
import place_error
import play_answers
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
OLD_S, MOST, MOST_A_TASK, LOST_S, LEAVES = 45 * 60, 2, 4, 1200, 1  # Seconds; answers a play; answers a task; seconds after which a job counts as lost; processes that mass leaves free while the loop plays.
MASS = dict(pieces=60, each=1, fewest=40, right=.25, tries=2, used=[], until=None, like=[])  # One hand a piece, as many different pieces as can be grasped.
NEW_FROM, LIVE = 5001, Path('/mnt/dockyard/lego-robot-data/data/piles')  # Piles from this number on were built for the loop and come first.
TRIES, BUDGET_S, SPACED = 7, 150., .3  # Moments of one play asked about at most; processor's seconds after which no other moment is begun; seconds between two of them.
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
        facts, why = twin_rule.twin_of(place_error.ARM, folder)
        twin_rule.keep(folder, facts)
        if why:
            named.append(why)
        return dict(folder=str(folder), named=named, frames=dict(seen=sight.get('seen150'), start=sight['start'], closes=sight['closes']), turn_deg=round(row['start_turn'], 1), side_mm=round(row['start_side'], 1))
    except Exception as error:
        return dict(folder=str(folder), named=[f'not measured: {type(error).__name__}'], frames=None, trace=traceback.format_exc()[-600:])


def audited_out(folder):
    """The same for an answer that first lets go of another piece: such a way goes up and over by its nature, so it is measured by the limits of lesson_list.py."""
    audit = audited(folder)
    if audit['frames'] is None:
        return audit
    entry, arm = json.loads((Path(folder) / 'trajectory.json').read_text())['correction'], place_error.ARM
    named = [rule for rule in audit['named'] if rule in ('through itself', 'behind', 'reserved', 'never closes', 'both twins as far', 'not the short side')]
    if off_its_plan(Path(folder)):
        named.append('off its own plan')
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


def play(args, line):
    folder, rows = args.loop / 'plays', []
    arm, recording, motion, taken = loop_answers.opened(folder, line)
    chosen, seen = moments(arm, line, recording, motion, taken)
    near, free, right = loop_answers.look.near, loop_answers.look.free, loop_answers.look.right
    began, good, time_of = time.process_time(), 0, lambda k: float(taken['time_s'][k])

    def attempt(k, name, fits, after):
        loop_answers.AFTER = after
        try:
            row = answer_out(args, arm, folder, line, recording, motion, taken, k) if name == WRONG else loop_answers.answer(types.SimpleNamespace(out=args.work / 'made'), arm, folder, line, recording, motion, taken, k, name, fits)
        except Exception as error:
            row = dict(decision=k, moment=name, result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()[-600:])
        if row.get('saved'):
            row['audit'] = (audited_out if name == WRONG else audited)(row['saved'])
        rows.append(row)
        return bool(row.get('saved') and not row['audit']['named'])
    wrong = wrong_moment(line, taken, own_attempts.lift_tick(motion, recording.pile.part_bytes[line['target']], line['target']) or len(motion['tick_joint_positions_rad']))
    if wrong is not None:  # The gravest mistake first, then one of the others.
        good += attempt(wrong, WRONG, None, False)
    for row in chosen:
        if good < MOST and (wrong is None or row is not chosen[-1] or len(chosen) == 1):
            good += attempt(*row)
    tried = [k for k, *_ in chosen]
    for some, name in ((near, 'at the piece'), (free, 'on the way')):  # No lesson yet: other moments of the same play, first those just before the ones that got no answer, then the last ones.
        middle = time_of(tried[0]) if tried else time_of(some[-1]) if some else 0.
        for k in sorted(some, key=lambda k: (time_of(k) > middle, abs(time_of(k) - middle))):
            if good or len(rows) >= TRIES or time.process_time() - began > BUDGET_S:
                break
            if all(abs(time_of(k) - time_of(other)) >= SPACED for other in tried):
                tried.append(k)
                fits = right(k)
                good += bool(fits) and attempt(k, name, fits, False)
    return rows, seen


def job(asked):
    args, what, thing = asked
    began, rows, seen = time.time(), [], []
    restored()
    try:
        if what == 'play':
            rows, seen = play(args, thing)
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
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()[-800:]))
    if what == 'play':
        (args.work / 'looked' / f"{thing['attempt']}.json").write_text(json.dumps(dict(attempt=thing['attempt'], rows=rows, seen=seen, seconds=round(time.time() - began, 1)), default=float, indent=1))
    return what, thing, rows, round(time.time() - began, 1)


def lines(path):
    """The whole lines of a growing file."""
    return [json.loads(line) for line in path.read_text().rpartition('\n')[0].splitlines() if line.strip()] if path.exists() else []


def seconds_of(stamp):
    if isinstance(stamp, (int, float)):
        return float(stamp)
    when = datetime.fromisoformat(str(stamp).replace('Z', '+00:00'))
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()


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
        self.counts, self.waits = Counter(), []
        self.tasks, self.held_read = Counter(line.get('task') for line in lines(self.loop / 'answered.jsonl')), 0

    def held(self):
        """The other list's answers count towards the same tasks."""
        rows = lines(self.loop / 'answered-held.jsonl')
        for row in rows[self.held_read:]:
            if row.get('task') or row.get('target') is not None:
                self.tasks[row.get('task') or f"{row['trajectory'].split('/')[0]}/{row['target']}"] += 1
        self.held_read = len(rows)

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
        if not why and self.tasks[task] >= MOST_A_TASK:
            why = 'enough for this task'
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
        line = dict(trajectory=name, command=doc['command']['phrase'], kind=kind, source=source, from_attempt=attempt, made_at=time.time(), task=task, target=doc['command']['target_index'], recording_id=doc['recording_id'], recording_sha256=doc['recording_sha256'], frames=audit['frames'], turn_deg=audit['turn_deg'], side_mm=audit['side_mm'], played_at=played)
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
        path.with_suffix('.partial').write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(timespec='seconds'), minutes_from_play_to_answer_10_50_90=waits, counts=dict(self.counts.most_common()), **more), indent=1))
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
    out, fresh, matt, lots, taken, last_look = {}, [], matt_plays.Plays(args.work), [], handed_before(args), 0.
    with multiprocessing.get_context('spawn').Pool(args.processes, begin, maxtasksperchild=12) as pool:
        while True:
            now, stopping = time.time(), (args.loop / 'STOP').exists()
            stopping = stopping or bool(ends and now > ends)
            if now - last_read > 5:
                last_read = now
                barred |= matt_plays.test_piles()
                matt.look()
                if not lots and now - last_look > 30:
                    last_look, lots = now, adoptable(barred, taken)
                desk.held()
                for line in lines(args.loop / 'plays/attempts.jsonl')[int(looked):]:
                    looked += 1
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
                    else:
                        fresh.append(line)
                fresh.sort(key=lambda line: seconds_of(line['played_at']))
                old = [line for line in fresh if now - seconds_of(line['played_at']) > OLD_S]
                desk.counts['play, skipped, too old'] += len(old)
                fresh = fresh[len(old):]
            for key, (began, answer) in list(out.items()):
                if answer.ready():
                    del out[key]
                    what, thing, rows, seconds = answer.get()
                    desk.counts[f'{what}, jobs'] += 1
                    desk.counts[f'{what}, seconds'] += round(seconds)
                    attempt, played = (thing['attempt'], seconds_of(thing['played_at'])) if what == 'play' else (None, None)
                    given, names_given, left = 0, [], Counter()
                    for row in rows:
                        if row.get('saved'):
                            try:
                                source = dict(like='mass', adopt='mass', matt='play').get(what, what)
                                over = desk.give(row, source, f'matt/{thing[0]}' if what == 'matt' else attempt, played)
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
                    if what in ('matt', 'like'):
                        play = thing[0] if what == 'matt' else thing[1]
                        if matt.back(what, play, names_given, left):
                            print(datetime.now(timezone.utc).strftime('%H:%M:%S'), "Matt's play", play, 'done', flush=True)
                    if what == 'play':
                        desk.counts['play, answered' if given else 'play, no moment found' if not rows else 'play, moment but no answer'] += 1
                        print(datetime.now(timezone.utc).strftime('%H:%M:%S'), attempt, thing['command'], [(row.get('moment'), row['result'][:50], (row.get('audit') or {}).get('named')) for row in rows], 'handed over', given, f'{(time.time() - played) / 60:.1f} min after the play, {seconds} s', flush=True)
                elif now - began > LOST_S:
                    del out[key]
                    desk.counts['jobs lost'] += 1
                    if key[0] in ('matt', 'like'):
                        matt.back(key[0], key[1], [], {'job lost': 1})
            if stopping and not out:
                break
            busy = Counter(key[0] for key in out)
            while not stopping and len(out) < args.processes:
                if matt.waiting() and (asked_for := matt.next(mass_piles(barred, hashes, 0, known))):
                    what, play, more = asked_for
                    if what == 'matt':
                        out[what, play] = time.time(), pool.apply_async(job, ((args, what, (play, matt.open[play]['doc'], more)),))
                    else:
                        folder = args.work / 'like' / play
                        for part in ('states', 'all/trajectories'):
                            (folder / part).mkdir(parents=True, exist_ok=True)
                        for link in ('piles', 'robot', '.rust-pile-flat-index.json'):
                            if not (folder / 'all' / link).is_symlink():
                                (folder / 'all' / link).symlink_to(DATA / 'data' / link)
                        out[what, play, more] = time.time(), pool.apply_async(job, ((args, what, (more, play, dict(like=matt.open[play]['like'], pieces=2))),))
                    continue
                if fresh:
                    line = fresh.pop()
                    out['play', line['attempt']] = time.time(), pool.apply_async(job, ((args, 'play', line),))
                    continue
                if lots and busy['adopt'] < max(1, args.processes - (LEAVES if looked else 0)):
                    lot = lots.pop(0)
                    out['adopt', lot[0].name] = time.time(), pool.apply_async(job, ((args, 'adopt', (lot[0].name, lot)),))
                    busy['adopt'] += 1
                    continue
                if args.no_mass or busy['mass'] >= max(1, args.processes - (LEAVES if looked else 0)):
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
            if now - spoken > 30:
                spoken = now
                desk.status(waiting=len(fresh), running=[' '.join(key) for key in out], seed=args.seed, stopping=stopping)
            time.sleep(.5)
    desk.status(waiting=len(fresh), running=[], seed=args.seed, stopping=True)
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
