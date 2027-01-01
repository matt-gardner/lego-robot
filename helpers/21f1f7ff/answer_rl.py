"""The planner's answers to RL starts on which all tries failed: one run over all failed plays that have none yet, then it ends.

usage, from a checkout of main, with the Python of requirements.txt:
  python helpers/21f1f7ff/answer_rl.py                    answer what is open, hand the good answers over
  python helpers/21f1f7ff/answer_rl.py --list             only name what is open
  python helpers/21f1f7ff/answer_rl.py --try OUT          answer into OUT, hand nothing over (a test)
  python helpers/21f1f7ff/answer_rl.py --attempts NAME ... or @FILE      only these plays, of any age
  more: --again (also what was answered before), --processes 4, --names u (how the plays' names begin), --loop, --work

It needs Linux on ARM with Python 3.12, such as the helpers' containers, with /mnt/data: the physics engine f6164ab7... is a Linux build, and the camera pictures are drawn with EGL. It does not run on the Mac itself.
There is no limit on a play's age.

Plays are read from LOOP/plays as for the loop: attempts.jsonl, motion/NAME.npz, decisions/NAME.npz, states/NAME.states if kept. Each failed grasp or place on a pile that may be taught is looked at, its moments before the lift are asked about,
each answer is carried out in the physics engine and audited, and at most two a play go to LOOP/answered/trajectories with a line in LOOP/answered.jsonl (``from_rl``, ``beyond_the_usual``). A pile and piece may have six: the usual four and two more.
LOOP/rl-answers.jsonl says what became of every play; those named there, and those that the former standing worker looked at, are not asked again. A play takes 1 to 2 minutes of one processor and about 400 MB.
Do not run it beside ``loop_worker.py run``: both would answer the same plays.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT, E = HERE.parents[2], Path('/mnt/data/lego-planner-takeover')
for name, value in dict(PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', SO101_ROBOT_ASSETS=str(E / 'data/robot/assets'), SEEN_PIXELS='640', TRY_SECONDS='300', LEGOPHYS_CONTACT_THREADS='1', MUJOCO_GL='egl').items():
    os.environ.setdefault(name, value)
for folder in ('src', 'scripts', 'experiments/planner_takeover'):
    sys.path.insert(0, str(ROOT / folder))

import argparse
from collections import Counter
import json
import multiprocessing
import time
import traceback
import types

import loop_worker as W


def barred():
    data = W.DATA / 'data'
    files = HERE.with_name('banned-any-size.txt'), *(W.DATA / 'work' / name for name in ('matt-queue/test-piles.txt', 'matt-queue/measuring-piles.txt', 'far-test/piles.txt', 'displaced/test-piles.txt'))
    return W.reserved_piles(data)[0] | W.evaluation_piles(data) | W.guard_piles(data) | set().union(*(path.read_text().split() for path in files if path.exists()))


def one_play(job):
    """``(line, [answers], what was asked, seconds)``: the first moments all, the others until two answers are clean."""
    args, line = job
    began, rows = time.time(), []
    try:
        W.restored()
        asked = W.looked_at(args, line)
        for row in [*asked['first'], *(('more', row) for row in asked['more'])]:
            if row[0] == 'more':
                if sum(bool(one.get('saved')) and not one['audit']['named'] for one in rows) >= W.MOST:
                    break
                row = row[1]
            W.restored()
            rows.append(W.ask(args, line, row))
    except Exception as error:
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()[-800:]))
    return line, rows, round(time.time() - began, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--loop', type=Path, default=W.DATA / 'loop')
    parser.add_argument('--work', type=Path, default=W.DATA / 'work/loop-worker')
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--names', default='u')
    parser.add_argument('--attempts', nargs='+', default=[], help='only these plays, of any age; @FILE reads names from a file')
    parser.add_argument('--again', action='store_true', help='also plays that were answered before')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--try', dest='trial', type=Path, metavar='OUT')
    args = parser.parse_args()
    args.attempts = [name for given in args.attempts for name in (Path(given[1:]).read_text().split() if given.startswith('@') else [given])]
    never, done = barred(), {row['attempt'] for row in W.lines(args.loop / 'rl-answers.jsonl')} | {path.stem for path in (args.work / 'looked').glob('*.json')}
    todo, left = [], Counter()
    for line in W.lines(args.loop / 'plays/attempts.jsonl'):
        name = line['attempt']
        if args.attempts and name not in args.attempts or not args.attempts and not name.startswith(args.names):
            continue
        why = 'succeeded' if line['success'] else 'neither grasp nor place' if line['command'] not in ('grasp', 'place') else 'pile not to be taught' if line['pile'] in never or W.ask_only(line['pile']) else \
            'another engine build' if line.get('engine_sha256', W.demo_recorder.ENGINE_SHA256) != W.demo_recorder.ENGINE_SHA256 else 'answered before' if name in done and not args.again else None
        if why:
            left[why] += 1
        else:
            todo.append(line)
    print(len(todo), 'plays to answer;', dict(left), flush=True)
    if args.list or not todo:
        print(*(line['attempt'] for line in todo), sep='\n')
        return
    out = args.trial or args.work
    (out / 'made').mkdir(parents=True, exist_ok=True)
    asks, desk = types.SimpleNamespace(loop=args.loop, work=out), None if args.trial else W.Desk(types.SimpleNamespace(loop=args.loop, work=args.work, now_seed=0))
    if desk:
        desk.held()
        W.begin()
    with multiprocessing.get_context('spawn').Pool(min(args.processes, len(todo)), W.begin, maxtasksperchild=6) as pool:
        for line, rows, seconds in pool.imap_unordered(one_play, [(asks, line) for line in todo]):
            given = []
            for row in rows:
                if desk and row.get('saved') and len(given) < W.MOST and desk.give(row, 'play', line['attempt'], W.seconds_of(line['played_at'])):
                    given.append('/'.join(Path(row['saved']).parts[-2:]))
            said = [(row.get('moment'), row['result'], (row.get('audit') or {}).get('named')) for row in rows]
            print(line['attempt'], line['pile'], line['command'], said, 'handed over' if desk else 'not handed over', given, seconds, 's', *(row['trace'] for row in rows if row.get('trace')), flush=True)
            if desk:
                with (args.loop / 'rl-answers.jsonl').open('a') as file:
                    file.write(json.dumps(dict(attempt=line['attempt'], at=time.time(), given=given, moments=said, seconds=seconds), default=str) + '\n')
    if desk:
        print(dict(desk.counts))


if __name__ == '__main__':
    main()
