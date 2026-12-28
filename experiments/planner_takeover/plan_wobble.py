"""Does the plan change its mind from decision to decision? usage: plan_wobble.py OUT.jsonl NAME=FOLDER ... [--kind whole] [--command grasp] [--first N]

Two plans in a row cover partly the same moments. Compared over these, at the hand: how far apart they put the point between the fingertips, and the wrist roll, at the last moment both cover (``apart_mm``, ``apart_deg``);
and ``back``: share of decisions at which the hand's way of the next half second goes against that of the last one (over 90 degrees, both over 3 mm). Only up to the first order to shut the jaws, or to the end without one.
Also what the roll does: ``rolled`` the sum of all roll up to there, ``net`` what is left of it from begin to end, in degrees. No scene, no judgement of right or wrong: only steadiness. One row an attempt, then a table by run.
"""
import json
from pathlib import Path
import sys

import numpy as np

import place_error
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT


def one(folder, line):
    with np.load(folder / 'motion' / f"{line['attempt']}.npz") as motion, np.load(folder / 'decisions' / f"{line['attempt']}.npz") as plans:
        told, joints, starts, ways = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), plans['time_s'], plans['plan_rad'].astype(float)
    ticks = np.rint(starts / DT).astype(int)
    first = ticks[0]
    shut = np.flatnonzero(told[first:, 5] < grasping.SHUT)
    until = first + int(shut[0]) if len(shut) else len(told) - 1
    known = [k for k, tick in enumerate(ticks) if tick <= until]
    site, apart, degrees = place_error.ARM.site, [], []
    for a, b in zip(known[:-1], known[1:]):
        later = round((starts[b] - starts[a]) * 30)
        if later < 1 or later >= ways.shape[1]:
            continue
        old, new = ways[a][-1], ways[b][ways.shape[1] - 1 - later]
        apart.append(float(np.linalg.norm(site(old)[:3] - site(new)[:3]) * 1e3))
        degrees.append(abs(float(np.degrees(old[4] - new[4]))))
    at = np.array([site(joints[min(tick, len(joints) - 1)])[:3] for tick in range(first, until + 1, 250)])
    steps, back = np.diff(at, axis=0) * 1e3, []
    for a, b in zip(steps[:-1], steps[1:]):
        if min(np.linalg.norm(a), np.linalg.norm(b)) > 3:
            back.append(float(a @ b) < 0)
    roll = np.degrees(joints[first:until + 1:25, 4])
    return dict(attempt=line['attempt'], kind=line['kind'], pile=line['pile'], success=bool(line['success']), closes=bool(len(shut)), seconds=round((until - first) * DT, 2), decisions=len(known), apart_mm=apart, apart_deg=degrees, back=back, rolled=round(float(np.abs(np.diff(roll)).sum()), 1), net=round(float(abs(roll[-1] - roll[0])), 1))


def main():
    words, options = [], {}
    rest = iter(sys.argv[1:])
    for word in rest:
        if word.startswith('--'):
            options[word] = next(rest)
        else:
            words.append(word)
    place_error.begin(Path('/mnt/data/lego-planner-takeover/data'))
    q = lambda values: '/'.join(f'{v:.1f}' for v in np.percentile(values, [25, 50, 75, 90])) if len(values) else '-'
    with open(words[0], 'w') as file:
        for item in words[1:]:
            name, _, path = item.partition('=')
            lines = [line for line in map(json.loads, (Path(path) / 'attempts.jsonl').read_text().rpartition('\n')[0].splitlines()) if line.get('motion', True) and options.get('--kind', '') in line['kind'] and options.get('--command', line['command']) == line['command']]
            rows = [one(Path(path), line) for line in lines[:int(options.get('--first', 10 ** 9))]]
            for row in rows:
                file.write(json.dumps(dict(row, run=name)) + '\n')
            print(f"{name}: {len(rows)} attempts, {sum(row['success'] for row in rows)} succeed, {sum(row['closes'] for row in rows)} close, after {q([row['seconds'] for row in rows if row['closes']])} s (25/50/75/90%)")
            print(f"   one plan against the next, attempt by attempt (middles): {q([np.median(row['apart_mm']) for row in rows if row['apart_mm']])} mm, roll {q([np.median(row['apart_deg']) for row in rows if row['apart_deg']])} deg; turns back {np.mean([np.mean(row['back']) for row in rows if row['back']]):.0%}; roll all in all {q([row['rolled'] for row in rows])}, of it left {q([row['net'] for row in rows])}")


if __name__ == '__main__':
    main()
