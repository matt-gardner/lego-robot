"""How often a failed grasp of the reinforcement learning run stands at the piece and does not close, and how many corrections teach the answer. usage: waits.py DATA OUT.jsonl ROUND_FOLDER [--processes 1]     goes on where it stopped

Training tries only (ROUND_FOLDER/attempts). Of every failed grasp the last decision before the first closing, or before the end if it never closes, is looked at: ``waited_s`` is how long the hand has stood within 5 mm and 5 degrees of
where it is there with the jaws open, and ``at`` how far it is from the nearest fitting grasp (from_rest.Judge). Limits fixed on 29 Dec before a row was seen:
ready    level at most 8 mm, high at most 8 mm, turn at most 10 degrees
waits    ready, stood for 1.5 s or more, and never closes at all
late     ready, stood for 1.5 s or more, then closes
Held-up hands (own_attempts.held_up) are counted apart.
"""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import signal

import numpy as np

import own_attempts
from from_rest import Judge
import new_starts
import place_error
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
LEVEL, HIGH, TURN, STOOD_S, LOOK_S = 8., 8., 10., 1.5, 90.
ARM = None


def look(job):
    global ARM
    data, folder, line = job
    if ARM is None:
        ARM = new_starts.begin(data)
    place_error.ARM = arm = ARM
    row = dict(attempt=line['attempt'], start=line['start'], pieces=line['pieces'], furthest=line['outcome'].get('furthest'))
    try:
        recording = load_trajectory(E / line['recordings'] / 'trajectories' / line['trajectory'], piles=data / 'piles', robots=data / 'robot')
        motion, taken = own_attempts.files(folder, line['attempt'])
        told, joints, target = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), line['target']
        first, ticks = line['outcome']['late_start']['tick'], [tick for tick, _ in taken]
        shut = told[:, 5] < grasping.SHUT
        closes = next((t for t in range(first + 1, len(told)) if shut[t] and not shut[t - 1]), None)
        k = max(k for k, tick in enumerate(ticks) if tick < (closes or len(told)))
        tick = ticks[k] if closes else len(joints) - 1
        here, start = arm.site(joints[tick]), tick
        while start - 25 > first and np.linalg.norm(arm.site(joints[start - 25])[:3] - here[:3]) < .005 and abs(np.degrees(joints[start - 25, 4] - joints[tick, 4])) < 5 and not shut[start - 25]:
            start -= 25
        poses = motion['body_poses_xyz_wxyz'].astype(float)
        now = poses[min(len(poses) - 1, int(np.searchsorted(motion['time_s'], tick * DT - 1e-6)))]
        row.update(closes=closes is not None, waited_s=round((tick - start) * DT, 2), decision=k, jaws_deg=round(float(np.degrees(joints[tick, 5])), 1), held_up=own_attempts.held_up(arm, told, joints, min(tick, len(told) - 1)),
                   from_piece_mm=round(float(np.linalg.norm(now[target, :3] - here[:3])) * 1e3))

        def enough(*_):
            raise TimeoutError
        signal.signal(signal.SIGPROF, enough)
        signal.setitimer(signal.ITIMER_PROF, LOOK_S)
        try:
            at = Judge(recording, target)(now, joints[tick]) if row['from_piece_mm'] < 90 else None
            row['at'] = at and {key: round(float(at[key]), 1) for key in ('level', 'high', 'turn')}
        except TimeoutError:
            row['at'] = 'too slow'
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
    except Exception as error:
        row['error'] = f'{type(error).__name__}: {error}'[:200]
    return row


def verdict(row):
    at = row.get('at')
    ready = isinstance(at, dict) and at['level'] <= LEVEL and abs(at['high']) <= HIGH and abs(at['turn']) <= TURN
    stood = row['waited_s'] >= STOOD_S
    if row['held_up']:
        return 'held up'
    if not row['closes']:
        return 'waits, ready' if ready and stood else 'ready at the end, no closing' if ready else 'stands elsewhere, no closing' if stood else 'still moving, no closing'
    return ('closes late, ready' if stood else 'closes, ready') if ready else 'closes in the wrong place'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('round', type=Path)
    parser.add_argument('--processes', type=int, default=1)
    args = parser.parse_args()
    done = {json.loads(line)['attempt'] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    lines = [json.loads(line) for line in (args.round / 'attempts/attempts.jsonl').read_text().rpartition('\n')[0].splitlines()]
    # From rest first, then one try of each task after the other.
    failed = [line for line in lines if line['command'] == 'grasp' and not line['success'] and line['attempt'] not in done]
    failed.sort(key=lambda line: (not line['start'].endswith('_rest'), int(line['attempt'].split('-')[2])))
    with multiprocessing.get_context('spawn').Pool(args.processes) as pool, args.out.open('a') as out:
        for row in pool.imap_unordered(look, [(args.data, args.round / 'attempts', line) for line in failed]):
            out.write(json.dumps(row) + '\n')
            out.flush()
    rows = [json.loads(line) for line in args.out.read_text().splitlines()]
    print(len(rows), 'failed grasps,', sum('error' in row for row in rows), 'not measured')
    rows = [row for row in rows if 'error' not in row]
    for name, some in (('from rest', [row for row in rows if row['start'].endswith('_rest')]), ('later starts', [row for row in rows if not row['start'].endswith('_rest')]), ('80+', [row for row in rows if row['pieces'] >= 80])):
        print(f'{name}: {len(some)}', dict(Counter(map(verdict, some)).most_common()))


if __name__ == '__main__':
    main()
