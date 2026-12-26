"""Let the planner play as a policy does: carry out half a second of its answer, ask again from where that led, and so on.

usage: replan_in_steps.py DATA OUT SET[:COMMAND[:KIND]]=COUNT ... [--seed 1] [--processes 6]

A policy is trained to give the planner's answer at every state and carries out only the first half second of it. An answer
that begins with waiting, or that takes back what the one before began, never gets anywhere then, although it succeeds when
it is carried out in one go. SETs are folders of continue_commands.py; COUNT states are drawn from each, and one saved answer
of each state is played again: once in one go, as saved, and once in steps. The planner is told nothing about its answer
before: neither where the hand was heading nor that it meant to close its jaws.

OUT gets a file for each state with every step, and the table that ``report`` prints. Done means that the planner itself finds
nothing left to do; the piece is then judged after another second. SETs and DATA are only read.
"""
import argparse
from collections import Counter
import itertools
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np

import continue_commands as commands
from continue_commands import DT, Moment, PATIENT_S, ROBOT, Slot, continuation, demo_recorder, grasping, planner

STEP = 250  # Ticks: half a second.
SLOWEST, MORE_S = 2., 5.  # Times the seconds in one go, and seconds more, after which it counts as not finished.
LEAST = 2., 2., 2.  # Millimetres and degrees of the hand, and degrees of the jaws. A step with less of each is a standstill.
DONE = 'at its goal already', 'in the middle already'
LIFTED = .01
MOST_BLIND = 6  # Steps in a row without an answer after which it counts as none.


def cases(sets, seed):
    """``[(state file, id of a saved answer)]``: one answer of each state, the piles as different as can be."""
    rng, found, piles = np.random.default_rng(seed), [], Counter()
    for text in sets:
        where, count = text.rsplit('=', 1)
        folder, command, kind = (where.split(':') + ['', ''])[:3]
        options = []
        for path in sorted((Path(folder) / 'states').glob('*.json')):
            for state in json.loads(path.read_text())['states']:
                options += [(state['recording'].split('/')[0], str(path), Path(row['saved']).name) for row in state['rows']
                            if row.get('saved') and command in ('', row['command']) and kind in ('', row['kind']) and Path(row['saved']).exists()]
        options, used = [options[i] for i in rng.permutation(len(options))], {path for path, _ in found}
        for _ in range(int(count)):
            options = [row for row in options if row[1] not in used]
            if not options:
                break
            pile, path, name = min(options, key=lambda row: piles[row[0]])
            piles[pile] += 1
            used.add(path)
            found.append((path, name))
    return found


def finished(row, command, trial, pressed):
    """Whether nothing is left to do, judged by the planner's own answer ``row``."""
    if command == 'grasp':
        return pressed and trial.demo.pose[2] - trial.demo.start[2] > LIFTED
    return bool(row and row.get('no_plan') and str(row['why']).endswith(DONE))


def answer(slot, trial, arm, command, target, goal):
    """What the planner says from here: ``(last report, the continuation, whether the jaws hold the piece)``."""
    recorder = trial.demo.recorder
    pressed = grasping.both_jaws_press(recorder) and commands.grips(recorder)
    lifted = pressed and bool(recorder.carriers()[1] < .1)
    if finished(None, command, trial, pressed):
        return None, None, pressed
    moment = Moment(trial)
    begin = lambda: continuation.start_command(slot.begin(moment), command, target, goal, True)
    last, began = (None, None), time.time()
    demo_recorder.ATTEMPT_LIMIT = commands.TRY_S[command]
    for last in continuation.goings(command, begin, pressed=pressed, lifted=lifted, closing=False, toward=None):
        if time.time() - began > commands.ANSWER_S[command]:
            break
    demo_recorder.ATTEMPT_LIMIT = PATIENT_S
    return *last, pressed


def verdict(trial, command, goal):
    """After another second of rest: whether the outcome holds, and by how much."""
    demo, recorder = trial.demo, trial.demo.recorder
    if command == 'view':
        seen = planner.image_position(demo.arm.site(recorder.q[-1], 'wrist_cam'), demo.centre(), planner.camera_fovy(demo.arm))
        off = 1. if seen is None else max(abs(seen[0] - .5), abs(seen[1] - .5))
        return off <= .15, dict(off_centre=float(off))
    before = demo.pose[:3].copy()
    for tick in range(500):
        trial._tick(recorder.request)
        if tick == 399:
            before = demo.pose[:3].copy()  # A pushed piece may still slide a little when its hand stops.
    moved = float(np.linalg.norm(demo.pose[:3] - before) * 1e3)
    if command == 'grasp':
        rise = float((demo.pose[2] - demo.start[2]) * 1e3)
        return rise > 8 and moved < 2, dict(rise_mm=rise, moved_mm=moved)
    centre = demo.resting_centre() if command == 'place' else demo.centre()
    error, height = float(np.linalg.norm(centre[:2] - goal) * 1e3), float((demo.points()[:, 2].min() - planner.TABLE_Z) * 1e3)
    return error <= (10 if command == 'place' else 8) and moved <= .5 and (command == 'push' or abs(height) <= 1), dict(goal_error_mm=error, height_mm=height, moved_mm=moved)


def play(job):
    data, out, path, name = job
    file = out / 'states' / f'{name}.json'
    if file.exists():
        return
    result = dict(state=path, answer=name, steps=[])
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=data / 'engine')
        arm = planner.Arm(str(data / 'robot' / ROBOT))
        args = argparse.Namespace(data=data, validation=False, standing_only=False, only=None, again=list(commands.UNCHANGED))
        choice = None
        for _, trial, state, _, _ in commands.kept_states(args, arm, path, 0, None):
            choice = next((asked for key, asked in state['asked'] if key == name), None)
            if choice:
                break
        if not choice:
            raise ValueError('the answer is not among the state\'s')
        command, target, goal, differs = choice
        row = next(row for old in json.loads(Path(path).read_text())['states'] for row in old['rows'] if row.get('saved') and Path(row['saved']).name == name)
        folder = Path(row['saved'])
        with np.load(folder / 'motion.npz') as motion:
            phases = motion['tick_phase'][state['tick']:]
        ends = np.flatnonzero(np.isin(phases, dict(place=('retract',), push=('retract', 'rest'), view=('view',), grasp=('hold',))[command]))
        once = (int(ends[0]) if len(ends) else len(phases)) * DT
        result.update(set=str(Path(path).parent.parent), command=command, target=target, goal=goal, differs=differs, kind=row['kind'], stage=row['stage'], made=state.get('made'), once_s=once)
        continuation.start_command(trial, command, target, goal, differs == 'own')
        slot, recorder, began = Slot(), trial.demo.recorder, len(trial.demo.recorder.requested)
        rest, told, waited = None, [], 0
        for _ in range(math.ceil((once * SLOWEST + MORE_S) / DT / STEP)):
            clock = time.time()
            report, going, pressed = answer(slot, trial, arm, command, target, goal)
            if finished(report, command, trial, pressed):
                success, facts = verdict(trial, command, goal)
                result.update(end='done', success=bool(success), **facts)
                break
            blind = not report or not report['success']
            if blind and (rest is None or not len(rest) or waited == MOST_BLIND):
                result.update(end='no answer', success=False, why=str(report and report['why']), stood=dict(pressed=bool(pressed), touches=grasping.arm_touches(trial.demo.world)))
                break
            tick = len(recorder.requested)
            waited = waited + 1 if blind else 0
            if not blind:
                rest, told = np.array(going.recorder.requested[tick:], float), list(going.recorder.tick_phase[tick:])
            plan, rest, phase, told = rest[:STEP], rest[STEP:], told[:STEP], told[STEP:]  # Without an answer the last plan goes on, as a policy would do something too.
            first, old, piece = arm.site(recorder.q[-1]), np.array(recorder.q[-1]), trial.demo.pose.copy()
            for request in plan:
                trial._tick(request)
            recorder.spent = 0.
            last, new = arm.site(recorder.q[-1]), np.array(recorder.q[-1])
            result['steps'].append(dict(at_s=(tick - began) * DT, kind='no answer' if blind else report['kind'], why=report and report['why'], phases=list(dict.fromkeys(map(str, phase))), pressed=bool(pressed),
                                        left_s=(len(plan) + len(rest)) * DT, mm=float(np.linalg.norm(last[:3] - first[:3]) * 1e3), deg=math.degrees(grasping.turn_between(last[3:], first[3:])),
                                        jaw_deg=float(np.degrees(new[5] - old[5])), piece_mm=float(np.linalg.norm(trial.demo.pose[:3] - piece[:3]) * 1e3), seconds=time.time() - clock))
        else:
            result.update(end='not finished in time', success=False)
        result['steps_s'] = (len(recorder.requested) - began) * DT - (1. if result['end'] == 'done' and command != 'view' else 0.)
    except Exception as error:
        result.update(end='error', success=False, why=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-1200:])
    partial = file.with_suffix('.partial')
    partial.write_text(json.dumps(result))
    partial.rename(file)
    print(time.strftime('%H:%M:%S'), line(result), flush=True)


def still(step):
    return step['mm'] < LEAST[0] and step['deg'] < LEAST[1] and abs(step['jaw_deg']) < LEAST[2]


def line(row):
    stalls = [step for step in row['steps'] if still(step)]
    kinds = ' > '.join(f'{kind} x{len(list(group))}' for kind, group in itertools.groupby(step['kind'] for step in row['steps']))
    return f"{row.get('command')} {row.get('kind')} ({row.get('stage')}, {row.get('made')}): {row['end']}, {'works' if row['success'] else 'FAILS'}; {row.get('once_s', 0):.1f} s in one go, {row.get('steps_s', 0):.1f} in {len(row['steps'])} steps, " \
           f"{len(stalls)} still {Counter((step['kind'], '+'.join(step['phases'])) for step in stalls).most_common(3) if stalls else ''}; {kinds} {row.get('why', '')}"


def report(out):
    rows = [json.loads(path.read_text()) for path in sorted((out / 'states').glob('*.json'))]
    text = []
    for command in ('place', 'push', 'view', 'grasp'):
        some = [row for row in rows if row.get('command') == command]
        done = [row for row in some if row['success']]
        if some:
            text.append(f"{command}: {len(done)} of {len(some)} finish in steps; ends {dict(Counter(row['end'] for row in some))}; seconds, steps against one go, of those that finish: "
                        + (f"median {np.median([row['steps_s'] for row in done]):.1f} against {np.median([row['once_s'] for row in done]):.1f}, ratio median {np.median([row['steps_s'] / max(row['once_s'], .5) for row in done]):.2f}, "
                           f"largest {max(row['steps_s'] / max(row['once_s'], .5) for row in done):.2f}" if done else 'none')
                        + f"; standstill in {np.mean([still(step) for row in some for step in row['steps']] or [0]):.0%} of {sum(len(row['steps']) for row in some)} steps")
    text += [f"no result: {len([row for row in rows if 'command' not in row])}", ''] + [line(row) for row in sorted(rows, key=lambda row: (row['success'], str(row.get('command'))))]
    return '\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('sets', nargs='*')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--processes', type=int, default=6)
    args = parser.parse_args()
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    listed = args.out / 'cases.json'
    if not listed.exists():
        listed.write_text(json.dumps(cases(args.sets, args.seed), indent=1))
    jobs = [(args.data, args.out, *case) for case in json.loads(listed.read_text())]
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(play, jobs, chunksize=1):
            pass
    text = report(args.out)
    (args.out / 'report.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    sys.exit(main())
