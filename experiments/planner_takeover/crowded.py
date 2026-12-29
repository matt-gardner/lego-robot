"""Why grasps fail in crowded piles: the first thing in time that goes wrong in every failed attempt, 80 pieces and more against fewer. usage: crowded.py NAME=ROWS.jsonl=ATTEMPTS_FOLDER [...] [--touch 0.25] [--level 4] [--turn 10] [--high 4]

ROWS are first_error.py's, with --quick; training plays only. Whole grasps, and whole places up to the first closing. Limits fixed on 29 Dec before any row was seen. In the order of time:
hidden      from when the hand is within 70 mm of the piece until it touches a neighbour, closes or ends, no decision shows 150 pixels (320x240) of it
touch       before the first closing the hand touches another piece (not the table) for --touch s without a break. (Whether the plan's aim was wrong just before was meant to split this; it was dropped after a look at 65 rows of
            dagger-7: plans that early mostly do not reach the grasp, so their last row is no aim and was "wrong" in every touch, successes too. STANDS below, how the hand stands at the first closing, was added then.)
wrong piece at the first closing no fitting grasp of the told piece within 70 mm, or within half a second both jaws are on the same other piece and not on the told one
pushed away (before "wrong piece") up to the first closing the told piece has moved over --pushed mm, no neighbour touched for long before
place, turn, place and turn, too high, too low     at the first closing outside --level, --turn, --high
no closing  it stood right (inside all three) and never closed; or it never stood right
lost        lifted 5 mm, then lost; right: all right at the closing and yet not lifted
A frequent event is a cause only as far as it is rarer in successes: ``met`` gives for successes and failures the share in which hidden, touch and held-up occur at all.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

DT, PIXELS = .002, 150
GROUPS = ('under 40', '40-79', '80+')
ORDER = ('hidden', 'touch', 'pushed away', 'wrong piece', 'place', 'turn', 'place and turn', 'too high', 'too low', 'right, not lifted', 'stood right, no closing', 'never right, no closing', 'lost after lift')


def group(pieces):
    return GROUPS[0] if pieces < 40 else GROUPS[1] if pieces < 80 else GROUPS[2]


def neighbour_touch(rows, target, begin, end, least):
    """The tick at which the first touch of another piece begins that lasts ``least`` ticks, between ``begin`` and ``end``, or None. ``rows`` [[tick, [[link, piece, ...], ...]], ...] change there."""
    start = None
    for (tick, touched), after in zip(rows, [row[0] for row in rows[1:]] + [end]):
        other = any(piece not in (target, -1) for _, piece, *_ in touched)
        if other and start is None:
            start = max(tick, begin)
        if not other:
            start = None
        elif min(after, end) - start >= least and start < end:
            return start
    return None


def grips_other(rows, target, close):
    for tick, touched in rows:
        if close <= tick <= close + 250:
            on = {link: {piece for l, piece, *_ in touched if l == link} for link in (4, 5)}
            if (on[4] & on[5]) - {target, -1} and not (target in on[4] and target in on[5]):
                return True
    return False


STANDS = 'no fitting grasp near', 'grips another', 'beside', 'turned', 'too high', 'too low', 'pushed away', 'all right'


def stands(row, touches, target, close, args):
    """What is wrong at the first closing, several at once."""
    at = row['close']
    if not row['closings']:
        return []
    tests = dict(zip(STANDS, (at is None, grips_other(touches, target, close), bool(at) and at['level'] > args.level, bool(at) and abs(at['turn']) > args.turn, bool(at) and at['high'] > args.high, bool(at) and at['high'] < -args.high, row['pushed'] > args.pushed)))
    return [name for name, wrong in tests.items() if wrong] or ['all right']


def outside(at, args):
    return at is None or at['level'] > args.level or abs(at['turn']) > args.turn


def study(row, line, first, args):
    """(name, facts) of one attempt; name None for a success."""
    touches, target = line['outcome']['touches']['rows'], line['target']
    looks = row['looks']
    end = first + round((row['first_close'] if row['first_close'] is not None else row['length']) / DT)
    touch = neighbour_touch(touches, target, first, end, args.touch / DT)
    arrived = next((look['s'] for look in looks if look['near']), None)
    until = (touch - first) * DT if touch is not None else (end - first) * DT
    near = [look for look in looks if arrived is not None and arrived <= look['s'] <= max(until, arrived)]
    hidden = bool(near) and all(look['pixels'] < PIXELS for look in near)
    at = row['close']
    facts = dict(hidden=hidden, touch=touch is not None, held=any(look['held'] for look in looks), closed=bool(row['closings']), stands=stands(row, touches, target, end, args), close=at,
                 most_pixels=max(look['pixels'] for look in looks), arrive_pixels=near[0]['pixels'] if near else 0, first_close=row['first_close'], touch_s=None if touch is None else until, closings=row['closings'], lifted=row['lifted'], pushed=row['pushed'])
    if row['success']:
        return None, facts
    if row['lifted'] is not None:
        return 'lost after lift', facts
    if hidden:
        return 'hidden', facts
    if touch is not None:
        return 'touch', facts
    if row['pushed'] > args.pushed:
        return 'pushed away', facts
    if row['closings']:
        if at is None or grips_other(touches, target, end):
            return 'wrong piece', facts
        off, turned = at['level'] > args.level, abs(at['turn']) > args.turn
        return 'place and turn' if off and turned else 'place' if off else 'turn' if turned else ('too high' if at['high'] > 0 else 'too low') if abs(at['high']) > args.high else 'right, not lifted', facts
    stood = any(not outside(look['hand'], args) and abs(look['hand']['high']) <= args.high for look in looks)
    return 'stood right, no closing' if stood else 'never right, no closing', facts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sets', nargs='+')
    parser.add_argument('--touch', type=float, default=.25)
    parser.add_argument('--level', type=float, default=4.)
    parser.add_argument('--turn', type=float, default=10.)
    parser.add_argument('--high', type=float, default=4.)
    parser.add_argument('--pushed', type=float, default=3.)
    parser.add_argument('--touched', action='store_true', help='of the failures only those that touched the told piece and never lifted it')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    found = []
    for name, rows, folder in (item.split('=') for item in args.sets):
        lines = {line['attempt']: line for line in map(json.loads, (Path(folder) / 'attempts.jsonl').read_text().rpartition('\n')[0].splitlines())}
        for row in map(json.loads, Path(rows).read_text().splitlines()):
            if 'error' in row or row['kind'] != 'whole':
                continue
            with np.load(Path(folder) / 'decisions' / f"{row['attempt']}.npz") as file:
                first = round(float(file['time_s'][0]) / DT)
            verdict, facts = study(row, lines[row['attempt']], first, args)
            if args.touched and not row['success'] and (row['lifted'] is not None or not any(piece == row['target'] for _, touched in lines[row['attempt']]['outcome']['touches']['rows'] for _, piece, *_ in touched)):
                continue
            found.append(dict(facts, run=name, attempt=row['attempt'], command=row['command'], group=group(row['pieces']), pieces=row['pieces'], success=row['success'], grasped=row['success'] or row['lifted'] is not None, name=verdict))
    if args.out:
        args.out.write_text('\n'.join(map(json.dumps, found)) + '\n')
    for command in ('grasp', 'place'):
        some = [row for row in found if row['command'] == command]
        print(f'\n{command.upper()}: ' + '; '.join(f"{g} {sum(r['success'] for r in some if r['group'] == g)} of {sum(r['group'] == g for r in some)}" for g in GROUPS))
        lost = {g: [row for row in some if row['group'] == g and not row['success']] for g in GROUPS}
        for name in ORDER:
            counts = [sum(row['name'] == name for row in lost[g]) for g in GROUPS]
            if any(counts):
                print(f'  {name:26}' + ''.join(f'{count:5} ({count / max(1, len(lost[g])):4.0%})' for count, g in zip(counts, GROUPS)))
        for what in ('hidden', 'touch', 'held', 'closed'):
            print(f'  met: {what:24}' + ';  '.join(f"{g}: failed {np.mean([r[what] for r in lost[g]] or [0]):4.0%}, successes {np.mean([r[what] for r in some if r['group'] == g and r['success']] or [0]):4.0%}" for g in GROUPS))
        print('  STANDS at the first closing (share of those that closed; one attempt can have several):')
        for what in STANDS:
            print(f'    {what:22}' + ';  '.join(f'{g}: ' + ', '.join(f'{word} {sum(what in r["stands"] for r in rows)} of {len(rows)}' for word, rows in (('failed', [r for r in lost[g] if r['closed']]), ('successes', [r for r in some if r['group'] == g and r['success'] and r['closed']]))) for g in GROUPS))
        print('  pixels on arrival, 0/10/50%: ' + ';  '.join(f"{g} {'/'.join(f'{x:.0f}' for x in np.percentile([r['arrive_pixels'] for r in some if r['group'] == g] or [0], [0, 10, 50]))}" for g in GROUPS))
    print('\nruns', Counter((row['run'], row['command'], row['group'], row['success']) for row in found))


if __name__ == '__main__':
    main()
