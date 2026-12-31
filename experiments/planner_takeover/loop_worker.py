"""Standing worker of the continuous loop: every failed play becomes answers within minutes, standing hands in between. Form: LOOP/FORMAT.txt.

usage: loop_worker.py run LOOP WORK --not-piles FILE ... [--processes 4] [--seed 201] [--no-mass] [--minutes N]      until LOOP/STOP; goes on where it stopped
       loop_worker.py test LOOP WORK RECORDING_FOLDER ...                       audits copies of finished recordings and hands them over as source "test"
       loop_worker.py sheet LOOP WORK [--last 30]                               folders of the newest answers, for sheets_of.py

plays    LOOP/plays/attempts.jsonl, newest first; only failed grasps and places, of allowed piles, at most OLD_S old. What is older is skipped and counted.
         Moments of loop_answers.py: stands wrong, closes empty, aims wrong, after an empty closing; at most two a play. Where there are more, every second play (by a hash of its name) has one of its closings replaced by the moment after it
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
from pathlib import Path
import shutil
import sys
import time
import traceback
import types

import side_scenes as side  # First: sets thread counts before numpy.
import numpy as np

import loop_answers
import next_set_audit
import own_attempts
import place_error
import stand_mass
import turned_blind
from arrival import arrived
from guard import guard_piles
from other_targets import evaluation_piles, reserved_piles
from rl_starts import ask_only
from so101 import corrections
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.sft_view import SftView, upcoming_piles
from so101.trajectory_data import load_trajectory

DATA = loop_answers.DATA
OLD_S, MOST, MOST_A_TASK, LOST_S, LEAVES = 45 * 60, 2, 4, 900, 1  # Seconds; answers a play; answers a task; seconds after which a job counts as lost; processes that mass leaves free while the loop plays.
MASS = dict(pieces=3, each=1, fewest=40)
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
        return dict(folder=str(folder), named=named, frames=dict(seen=sight.get('seen150'), start=sight['start'], closes=sight['closes']), turn_deg=round(row['start_turn'], 1), side_mm=round(row['start_side'], 1))
    except Exception as error:
        return dict(folder=str(folder), named=[f'not measured: {type(error).__name__}'], trace=traceback.format_exc()[-600:])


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
    for k, name, fits, after in chosen:
        loop_answers.AFTER = after
        try:
            row = loop_answers.answer(types.SimpleNamespace(out=args.work / 'made'), arm, folder, line, recording, motion, taken, k, name, fits)
        except Exception as error:
            row = dict(decision=k, moment=name, result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()[-600:])
        if row.get('saved'):
            row['audit'] = audited(row['saved'])
        rows.append(row)
    return rows, seen


def job(asked):
    args, what, thing = asked
    began, rows, seen = time.time(), [], []
    restored()
    try:
        if what == 'play':
            rows, seen = play(args, thing)
        elif what == 'mass':
            name, seed = thing
            out = args.work / 'mass'
            stand_mass.one_pile((types.SimpleNamespace(data=DATA / 'data', out=out, corrections=out / 'all', seed=seed, flow='arrived', near=True, three=True, two=False, small=False, alone=False, sinking=True, hands_three=True, evaluation=False, panel=None, **MASS), name))
            restored()
            rows = json.loads((out / 'states' / f'{name}-{seed}.json').read_text())['rows']
            for row in rows:
                if row.get('saved'):
                    row['audit'] = audited(row['saved'])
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
        task = f"{doc['pile_id']}/{doc['command']['target_index']}" + (f'/{self.args.now_seed}' if source == 'mass' else '')
        why = ', '.join(audit['named'])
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


def mass_piles(barred, hashes, seed, known):
    """Allowed piles in this seed's order, new ones too; sizes in ``known`` are read once."""
    for path in (DATA / 'data/piles').glob('pile_*/pile.json'):
        name = path.parent.name
        if name not in known:
            known[name] = None if name in barred or ask_only(name) else len(json.loads(path.read_text())['plan'])
            if known[name] and (not MASS['fewest'] <= known[name] <= 170 or stand_mass.planner_sha(path) in hashes):
                known[name] = None
    return sorted((name for name, size in known.items() if size), key=lambda name: hashlib.sha256(f'{seed} {name}'.encode()).hexdigest())


def run(args):
    desk = Desk(args)
    names, hashes = reserved_piles(DATA / 'data')
    barred = names | evaluation_piles(DATA / 'data') | guard_piles(DATA / 'data') | set(json.loads((DATA / 'other-commands/dagger-7/barred-piles.json').read_text())['barred']) | set().union(*(path.read_text().split() for path in args.not_piles))
    asked = {path.stem for path in (args.work / 'looked').glob('*.json')}
    known, order, looked, last_read, spoken, ends = {}, [], 0., 0., 0., time.time() + 60 * args.minutes if args.minutes else None
    out, fresh = {}, []
    with multiprocessing.get_context('spawn').Pool(args.processes, begin, maxtasksperchild=12) as pool:
        while True:
            now, stopping = time.time(), (args.loop / 'STOP').exists()
            stopping = stopping or bool(ends and now > ends)
            if now - last_read > 5:
                last_read = now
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
                    given = 0
                    for row in rows:
                        if row.get('saved'):
                            try:
                                given += desk.give(row, what, attempt, played)
                            except Exception as error:
                                desk.counts[f'{what}, not handed over: {type(error).__name__}: {error}'[:120]] += 1
                        else:
                            desk.counts[f"{what}, none: {row['result'][:50]}"] += 1
                    if what == 'play':
                        desk.counts['play, answered' if given else 'play, no moment found' if not rows else 'play, moment but no answer'] += 1
                        print(datetime.now(timezone.utc).strftime('%H:%M:%S'), attempt, thing['command'], [(row.get('moment'), row['result'][:50], (row.get('audit') or {}).get('named')) for row in rows], 'handed over', given, f'{(time.time() - played) / 60:.1f} min after the play, {seconds} s', flush=True)
                elif now - began > LOST_S:
                    del out[key]
                    desk.counts['jobs lost'] += 1
            if stopping and not out:
                break
            busy = Counter(key[0] for key in out)
            while not stopping and len(out) < args.processes:
                if fresh:
                    line = fresh.pop()
                    out['play', line['attempt']] = time.time(), pool.apply_async(job, ((args, 'play', line),))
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
                out['mass', name] = time.time(), pool.apply_async(job, ((args, 'mass', (name, args.seed)),))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=('run', 'test', 'sheet'))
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
    elif args.what == 'test':
        test(args)
    else:
        if not args.not_piles:
            sys.exit('--not-piles is needed')
        run(args)


if __name__ == '__main__':
    main()
