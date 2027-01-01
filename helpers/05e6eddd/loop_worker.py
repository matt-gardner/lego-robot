"""usage: loop_worker.py [--processes 4] [--plays FOLDER] [--source play|test] [--only ATTEMPT...] [--old]      The standing worker of loop/FORMAT.txt for what goes wrong after the lift, and for pushes. Runs until loop/STOP is there.

Every new FAILED place and push of rc5 in loop/plays, newest first: moments (loop_one.py find), the planner's whole rest of the command (continue_commands.py, one process a play), the audit (dagger_audit.py), the loop's own rules and the
trainer's (loop_one.py check). What passes is copied to loop/answered by one rename, then gets its line in answered-held.jsonl. Plays older than 45 minutes are skipped and counted. Its own log is loop-held-work/log.jsonl, one line a play, from which it
goes on after a restart; loop-held-work/ATTEMPT has the rest. ``--old`` takes plays of any age, ``--only`` just these; for a test.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import barred_piles
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

B, A = Path('/mnt/data/lego-planner-takeover'), Path('/tmp/audit')
L, O, W = B / 'loop', B / 'other-commands', B / 'other-commands/loop-held-work'
CHECKOUTS = {'3b4176af7d51086c387ac938f50bc87a35b082c0f6f3fb60261b3506b93fd5b9': '/workspace/lego-loop5', 'f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e': '/workspace/lego-loop8'}  # rc5 and rc6: a play is repeated and answered in the build that played it.
OLD_S, MOST, LIMIT_S = 45 * 60, 4, 120  # Seconds after which a play is too old; answers a task; seconds for one moment (in round 1 every good answer was found within 28, what took longer had none).
LADDER, LADDER_ENGINE, LADDER_S = '/workspace/lego-goalturn', 'f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e', 200  # helper/goal-turn; seconds for one moment.
FRESH = A / 'fresh-plays'  # There, and touched every few seconds, while plays wait or are worked on: made lessons then start nothing new.
parser = argparse.ArgumentParser()
parser.add_argument('--processes', type=int, default=6, help='moments worked on at once')
parser.add_argument('--plays', type=Path, default=L / 'plays')
parser.add_argument('--source', default='play')
parser.add_argument('--only', nargs='+')
parser.add_argument('--old', action='store_true')
parser.add_argument('--checkout', type=Path, help='answer and check with this checkout alone, such as one of main, in the engine it names; without the second try')
parser.add_argument('--work', type=Path, default=W, help='where it works and keeps its log; a play in that log is not tried again')
parser.add_argument('--dry', action='store_true', help='check, but hand nothing over; give another --work too')
parser.add_argument('--seconds', type=int, default=LIMIT_S, help='the most for one moment; 360 beside other work at a low priority, where all takes several times as long')
args = parser.parse_args()
W = args.work
LIMIT_S = args.seconds
names = lambda path: set(re.findall(r'pile_\d+', path.read_text()))
never = barred_piles.never  # Read anew for each play: Matt's test piles are added while this runs.
lock, room, W_LOG = threading.Lock(), threading.Semaphore(args.processes), W / 'log.jsonl'
W.mkdir(exist_ok=True)
data = O / 'rl-starts-1/data'
env = os.environ | dict(LEGOPHYS_CONTACT_THREADS='1', SO101_DATA=str(data), SO101_ROBOT_ASSETS=str(data / 'robot/assets'), SO101_LDRAW_SOURCE=str(data / 'catalog/source'), LP_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MALLOC_ARENA_MAX='1', PYTHONPATH='src:scripts')
python = str(Path.home() / 'venvs/continue/bin/python')


def lines(path):
    return [json.loads(text) for text in path.read_text().split('\n')[:-1] if text.strip()] if path.exists() else []


def tasks_answered():
    """How often each piece of each pile has an answer already, in both lists."""
    count = Counter()
    for path in L.glob('answered*.jsonl'):
        for row in lines(path):
            pile, target = row['trajectory'].split('/')[0], row.get('target')
            if target is None:
                try:
                    target = json.loads((L / 'answered/trajectories' / row['trajectory'] / 'trajectory.json').read_text())['command']['target_index']
                except (OSError, ValueError, KeyError):
                    continue
            count[pile, int(target)] += row.get('source') != 'test'
    return count


def script(*words, checkout=None, limit=LIMIT_S):
    """What a script printed as JSON lines."""
    command = [python, '-W', 'ignore', *map(str, words)] if checkout else ['bash', str(A / ('run_in.sh' if args.checkout else 'run.sh')), *map(str, words)]
    process = subprocess.Popen(command, cwd=checkout, env=env if checkout else os.environ | dict(NICE='0') | (dict(CHECKOUT=str(args.checkout)) if args.checkout else {}), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, wrong = process.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        end(process.pid)
        process.communicate()
        raise
    if process.returncode:
        raise RuntimeError((wrong or out)[-300:])
    return [json.loads(line) for line in out.splitlines() if line.startswith('{')]


def end(pid):
    """End a process and all it has started: the planner works in a process of its own below the script. They stay in the worker's group, so that ending that ends them too."""
    children = subprocess.run(['ps', '-o', 'pid=', '--ppid', str(pid)], capture_output=True, text=True).stdout.split()
    try:
        os.kill(pid, signal.SIGKILL)  # First, or it would start its worker anew.
    except ProcessLookupError:
        pass
    for child in children:
        end(int(child))


def publish(answer, row):
    saved = Path(answer['saved'])
    key = f"{answer['pile']}/{saved.name}"
    there, partial = L / 'answered/trajectories' / key, L / 'answered/trajectories' / answer['pile'] / f'.{saved.name}.part'
    there.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(saved, partial)
    os.rename(partial, there)
    with open(L / 'answered-held.jsonl', 'a') as file:
        file.write(json.dumps(dict(trajectory=key, command=answer['command'], kind=answer['kind'], source=args.source, from_attempt=row['attempt'], made_at=round(time.time()), target=answer['target'], round=row.get('round'), step=row.get('step'))) + '\n')


def one_moment(row, work, moment, ladder=False):
    """Answer one moment of a play in a process of its own and hand it over at once, whatever the play's other moment does. ``ladder``: once more, with the grips of the play page for hemmed-in pieces."""
    with room:
        began, answers = time.time(), []
        try:
            work.mkdir(exist_ok=True)
            (work / 'at.json').write_text(json.dumps({row['attempt']: [moment]}))
            script('scripts/continue_commands.py', data, work, '--attempts', args.plays, '--at', work / 'at.json', '--own-only', '--answers', '1', '--patience', '1', '--processes', '1', *(['--shove'] if ladder else []),
                   '--after-pick' if row['command'] == 'place' else '--before-push', '--from-commands', row['command'], '--commands', row['command'], checkout=args.checkout or (LADDER if ladder else CHECKOUTS[row.get('engine_sha256', next(iter(CHECKOUTS)))]), limit=LADDER_S if ladder else LIMIT_S)
            planned = time.time()
            script(A / 'dagger_audit.py', work, work / 'rows', work / 'left-out.txt')
            for answer in script(A / 'loop_one.py', 'check', work):
                if answer['saved'] and not answer['why']:
                    with lock:
                        if args.source != 'test' and tasks_answered()[answer['pile'], answer['target']] >= MOST:
                            answer['why'] = f'its task has {MOST} answers already'
                        elif not args.dry:
                            publish(answer, row)
                answers.append({key: answer.get(key) for key in ('saved', 'kind', 'why')} | dict(planner_s=round(planned - began), audit_s=round(time.time() - planned)))
            if not answers:  # A process that was killed, for example for want of memory, leaves a result without states.
                told = [json.loads(path.read_text()).get('error') for path in (work / 'states').glob('*.json')]
                answers.append(dict(saved=None, kind=moment[1], why=f'no answer: no result: {told}'[:300], planner_s=round(planned - began)))
        except subprocess.TimeoutExpired:
            answers.append(dict(saved=None, kind=moment[1], why=f'no answer: over {LADDER_S if ladder else LIMIT_S} s', planner_s=round(time.time() - began)))
        except Exception as error:  # noqa: BLE001 - the play's other moment goes on.
            answers.append(dict(saved=None, kind=moment[1], why=f'error: {type(error).__name__}: {error}'[-300:], planner_s=round(time.time() - began)))
        for answer in answers:
            answer.update(waited_s=round(began - row['played_at']) if row.get('played_at') else None, since_play_s=round(time.time() - row['played_at']) if row.get('played_at') else None)
        return answers


def one_play(row):
    began, name, tell = time.time(), row['attempt'], dict(attempt=row['attempt'], command=row['command'], played_at=row.get('played_at'), answers=[])
    work = W / name
    try:
        work.mkdir(exist_ok=True)
        found, = script(A / 'loop_one.py', 'find', args.plays, name, work / 'at.json')
        tell.update(moments=found['moments'], note=found['note'], find_s=round(time.time() - began))
        if found['moments']:
            moments = json.loads((work / 'at.json').read_text())[name]
            with ThreadPoolExecutor(len(moments)) as both:
                for (number, moment), answers in zip(enumerate(moments, 1), both.map(lambda job: one_moment(row, work / str(job[0]), job[1]), enumerate(moments, 1))):
                    tell['answers'] += answers
                    if not args.checkout and row['command'] == 'place' and row.get('engine_sha256') == LADDER_ENGINE and all('no answer: no plan' in str(answer['why']) and 'at its goal already' not in answer['why'] for answer in answers):
                        later.append((row, number, moment))
    except Exception as error:  # noqa: BLE001 - one play must not stop the others; the log tells it.
        tell['error'] = f'{type(error).__name__}: {error}'[-400:]
    tell.update(seconds=round(time.time() - began), since_play_s=round(time.time() - row['played_at']) if row.get('played_at') else None)
    with lock:
        with open(W_LOG, 'a') as file:
            file.write(json.dumps(tell) + '\n')
    good = sum(bool(answer['saved'] and not answer['why']) for answer in tell['answers'])
    print(time.strftime('%H:%M:%S'), name, row['command'], tell.get('moments'), tell.get('note') or '', f'{good} taught', [answer['why'] for answer in tell['answers'] if answer['why']], tell.get('error', '')[-200:], f"{tell['seconds']} s, {tell['since_play_s']} s after the play", flush=True)


def once_more(row, number, moment):
    """The ladder for a moment without a plan, in a folder of its own beside the first try. Its log is loop-held-work/ladder.jsonl."""
    answers = one_moment(row, W / row['attempt'] / f'{number}s', moment, ladder=True)
    with lock:
        with open(W / 'ladder.jsonl', 'a') as file:
            file.write(json.dumps(dict(attempt=row['attempt'], number=number, moment=moment, answers=answers)) + '\n')
    print(time.strftime('%H:%M:%S'), row['attempt'], 'LADDER', moment[1], [answer['why'] or 'TAUGHT' for answer in answers], [answer.get('since_play_s') for answer in answers], flush=True)


def usable(row):
    """Why a play is left alone, or None."""
    pile = row['trajectory'].split('/')[0]
    if row['command'] not in ('place', 'push') or row['success']:
        return 'not a failed place or push'
    if row.get('engine_sha256', next(iter(CHECKOUTS)) if args.old else None) not in CHECKOUTS:
        return 'another engine'
    if pile in never() or not int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5:
        return 'a pile that is never taught'
    if not args.old and time.time() - row.get('played_at', 0) > OLD_S:
        return 'older than 45 minutes'
    return None


seen, skipped, busy = {row['attempt'] for row in lines(W_LOG)}, Counter(), set()
waiting, later = [], []  # Plays; and moments without a plan, for the ladder.
with ThreadPoolExecutor(args.processes) as pool:
    told = time.time()
    while args.only or not (L / 'STOP').exists():
        for row in lines(args.plays / 'attempts.jsonl'):
            if row['attempt'] in seen or args.only and row['attempt'] not in args.only:
                continue
            seen.add(row['attempt'])
            if not row.get('played_at'):  # Then when its motion was written.
                try:
                    row['played_at'] = (args.plays / 'motion' / f"{row['attempt']}.npz").stat().st_mtime
                except OSError:
                    row['played_at'] = 0
            if why := usable(row):
                skipped[why] += 1
            else:
                waiting.append(row)
        waiting.sort(key=lambda row: row.get('played_at', 0))
        busy = {job for job in busy if not job.done()}
        while waiting and len(busy) < args.processes:
            row = waiting.pop()  # The newest.
            if why := usable(row):
                skipped[why] += 1
                continue
            busy.add(pool.submit(one_play, row))
        while later and not waiting and len(busy) < args.processes - 1:  # Only when no play waits, and one place is kept free for the next.
            job = later.pop()
            if not usable(job[0]):
                busy.add(pool.submit(once_more, *job))
        if waiting or busy:
            FRESH.touch()
        else:
            FRESH.unlink(missing_ok=True)
        if args.only and not waiting and not busy and not later:
            break
        if time.time() - told > 600:
            told = time.time()
            print(time.strftime('%H:%M:%S'), len(waiting), 'waiting,', len(busy), 'at work, left alone:', dict(skipped), flush=True)
        time.sleep(3)
print('END', dict(skipped), flush=True)
