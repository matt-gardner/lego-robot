"""Which moments of failed grasps to correct, for a round of attempts: hands that stay near the piece with open jaws, and hands under way. usage: practice_pick.py DATA ATTEMPTS OUT_HES OUT_WAY [--updates u11 ...] [--most 4]

Failed grasps on training piles that are taught (not barred, not only asked). OUT_HES is for own_attempts.py with RANKS (moments given in before-lift/chosen), OUT_WAY with FROM_REST=1 WAY_ONLY=1.
stays   before the first closing the hand stays within 10 mm and 10 degrees for over 2 s, under 40 mm beside the piece and under 60 mm over it, jaws open
stuck   of these: the order lies 4 mm or more under the hand (median) and it touches something for over half the time. Corrected from the last decision at which nothing is touched and the hand is 3 mm or more over where it
        touches next ("last free"), and from the one 2 s earlier, or 1 s where the try has no more ("hover"). Never from the stuck state itself.
waits   the others: 1 s into the stay ("wandering": the nearest right grasp, by the usual smallest move)
Of a task (pile and piece) at most --most moments in each of the two sets, different attempts first; tasks without any success and piles with 40 pieces and more first. The audit has the last word.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import new_starts
import numpy as np
from rl_starts import ask_only

DT, SHUT = .002, -.1


def last(rows, tick):
    return next((touched for start, touched in reversed(rows) if start <= tick), [])


def look(arm, folder, line):
    """``dict`` of what one failed attempt does near the piece, or None if it never stays there."""
    name, target, rows = line['attempt'], line['target'], line['outcome']['touches']['rows']
    with np.load(folder / 'motion' / f'{name}.npz') as motion:
        joints, told = motion['tick_joint_positions_rad'].astype(float), motion['requested_joint_targets_rad'].astype(float)
        pieces, times = motion['body_poses_xyz_wxyz'][:, target, :3].astype(float), motion['time_s']
    with np.load(folder / 'decisions' / f'{name}.npz') as decisions:
        ticks = [round(float(time) / DT) for time in decisions['time_s']]
    first = (line['outcome'].get('late_start') or {}).get('tick') or 0
    shuts = np.flatnonzero((told[first + 1:, 5] < SHUT) & (told[first:-1, 5] >= SHUT))
    end = first + int(shuts[0]) if len(shuts) else len(joints) - 1
    known = np.arange(first, end, 50)
    if not len(known):
        return None
    hands, rolls, best = np.array([arm.site(joints[k])[:3] for k in known]), np.degrees(joints[known, 4]), (0, 0)
    for a in range(len(known)):
        piece = pieces[min(len(pieces) - 1, np.searchsorted(times, known[a] * DT))]
        if np.linalg.norm(hands[a][:2] - piece[:2]) >= .04 or hands[a][2] - piece[2] >= .06:
            continue
        b = a
        while b + 1 < len(known) and np.linalg.norm(hands[b + 1] - hands[a]) < .01 and abs(rolls[b + 1] - rolls[a]) < 10:
            b += 1
        best = max(best, (b - a, a))
    if best[0] <= 20:
        return None
    start, stop = int(known[best[1]]), int(known[best[1] + best[0]])
    some = range(start, stop + 1, 50)
    under = np.median([arm.site(joints[k])[2] - arm.site(told[k])[2] for k in some])
    stuck = under >= .004 and np.mean([bool(last(rows, k)) for k in some]) > .5
    moments = []
    if stuck:
        for k in range(len(ticks) - 1, -1, -1):
            if ticks[k] >= start + 250 or ticks[k] < first or last(rows, ticks[k]):
                continue
            touch = next((tick for tick, touched in rows if tick > ticks[k] and touched), None)
            if touch is not None and arm.site(joints[ticks[k]])[2] - arm.site(joints[min(touch, len(joints) - 1)])[2] >= .003:
                moments = [(k, 'last free')]
                before = next((i for gap in (1000, 500) for i in range(k - 1, -1, -1) if ticks[k] - ticks[i] >= gap and ticks[i] >= first and not last(rows, ticks[i])), None)  # While another turn or side can still be chosen.
                if before is not None:
                    moments.append((before, 'hover'))
                break
    else:
        k = next((k for k, tick in enumerate(ticks) if tick >= start + 500), None)
        moments = [(k, 'wandering')] if k is not None else []
    return dict(stay_s=best[0] * .1, ticks=[start, stop], stuck=bool(stuck), under_mm=round(under * 1e3, 1), closes=bool(len(shuts)), moments=moments)


def write(out, folder, rows, chosen=None):
    (out / 'attempts').mkdir(parents=True)
    for name in ('attempts.jsonl', 'motion', 'decisions', 'states'):
        if (folder / name).exists():
            (out / 'attempts' / name).symlink_to((folder / name).resolve())
    if chosen:
        (out / 'before-lift/chosen').mkdir(parents=True)
        for name, moments in chosen.items():
            (out / 'before-lift/chosen' / f'{name}.json').write_text(json.dumps(moments))
    (out / 'only.txt').write_text(''.join(f'{name} {rank}\n' for name, rank in rows))
    (out / 'attempts/CLOSED').touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('hes', type=Path)
    parser.add_argument('way', type=Path)
    parser.add_argument('--updates', nargs='*')
    parser.add_argument('--most', type=int, default=4)
    parser.add_argument('--places', action='store_true', help='places that never lifted the piece, instead of grasps')
    parser.add_argument('--only', type=Path, help='attempts to look at')
    args = parser.parse_args()
    only = set(args.only.read_text().split()) if args.only else set()
    arm, tasks, solved, stays = new_starts.begin(args.data), defaultdict(list), Counter(), {}
    barred = set(json.loads((args.data.parent / 'other-commands/dagger-7/barred-piles.json').read_text())['barred']) | set((args.data.parent / 'other-commands/short-winner/piles.txt').read_text().split())
    for line in map(json.loads, (args.attempts / 'attempts.jsonl').read_text().rpartition('\n')[0].splitlines()):
        pile = line['trajectory'].split('/')[0]
        if line['command'] != ('place' if args.places else 'grasp') or args.only and not line['success'] and line['attempt'] not in only or args.updates and line['attempt'].split('-')[0] not in args.updates or pile in barred or ask_only(pile):
            continue
        solved[pile, line['target']] += line['success']
        if not line['success']:
            tasks[pile, line['target']].append(line)
    order = sorted(tasks, key=lambda task: (solved[task] > 0, tasks[task][0]['pieces'] < 40, solved[task], task))
    hes, way, chosen = [], [], {}
    for place, task in enumerate(order):
        rows = []
        for line in tasks[task]:
            if (args.attempts / 'motion' / f"{line['attempt']}.npz").exists() and (found := look(arm, args.attempts, line)):
                stays[line['attempt']] = found
                if found['moments']:
                    chosen[line['attempt']] = found['moments']
                    rows += [(rank, not found['stuck'], -found['stay_s'], line['attempt']) for rank in range(len(found['moments']))]
        hes += [(rank, place, name, rank + 2) for rank, _, _, name in sorted(rows)[:args.most]]
        kept = sorted(tasks[task], key=lambda line: not (args.attempts / 'states' / f"{line['attempt']}.states").exists())
        way += [(number, place, line['attempt'], 1) for number, line in enumerate(line for line in kept if line['kind'] == 'whole' or line['start'].endswith('_rest')) if number < args.most]
    write(args.hes, args.attempts, [row[2:] for row in sorted(hes)], chosen)
    write(args.way, args.attempts, [row[2:] for row in sorted(way)])
    (args.hes / 'stays.json').write_text(json.dumps(stays, indent=0))
    print(sum(map(len, tasks.values())), 'failed grasps of', len(tasks), 'tasks,', sum(not solved[task] for task in tasks), 'of them without a success; stay', len(stays), ', stuck', sum(row['stuck'] for row in stays.values()))
    print(args.hes.name, len(hes), 'moments', dict(Counter(chosen[row[2]][row[3] - 2][1] for row in hes)), ';', args.way.name, len(way), 'moments')


if __name__ == '__main__':
    main()
