"""The three standing checks of a policy's attempts in one go: grasps from rest, places while lowering, pushes.

usage: check_weights.py DATA OUT ATTEMPTS [ATTEMPTS ...] [--before OUT_OF_OTHER_WEIGHTS] [--processes 14]

Runs check_grasps_from_rest.py, places_course.py and pushes_course.py and writes OUT/weights.json. With ``--before`` the same
numbers of other weights stand beside it, and the pushes are measured with their limits. ``p`` is Fisher's exact test, two-sided:
the probability of a difference at least this unlikely if both weights were equally good. It takes the attempts as independent, though several may
begin from one pile. Where both began from the same starts with the same seeds, the lines ``same starts`` compare them pair by pair (sign test).
Only counts, so evaluation attempts may be checked.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).parent
STROKE = 5  # Millimetres toward the goal that count as pushed.


def fisher(a, n, b, m):
    """Two-sided p for ``a`` of ``n`` against ``b`` of ``m``."""
    if not n or not m:
        return None
    chance = lambda k: math.comb(n, k) * math.comb(m, a + b - k) / math.comb(n + m, a + b)
    each = [chance(k) for k in range(max(0, a + b - m), min(n, a + b) + 1)]
    return min(1., sum(p for p in each if p <= chance(a) * (1 + 1e-9)))


def sign(a, b):
    """Two-sided p for ``a`` changes one way and ``b`` the other, if both ways were equally likely."""
    return min(1., 2 * sum(math.comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b))


def places(rows):
    down = [row for row in rows if row['phase'] == 'place']
    count = lambda good: [sum(bool(good(row)) for row in down), len(down)]
    return {'places while lowering: succeed': count(lambda row: row['success']), 'places while lowering: within 10 mm when last held': count(lambda row: row['error_last_held'] <= 10),
            'places while lowering: middle, mm outward': float(np.median([row['out_last_held'] for row in down])) if down else None}


def from_rest(kind):
    """Folders name such attempts ``whole``, ``push whole`` or ``push from rest``."""
    return 'whole' in kind or 'rest' in kind


def pushes(rows):
    rest = [row for row in rows if from_rest(row['kind'])]
    near = [row for row in rows if not from_rest(row['kind']) and row['kind'] != 'push near']  # Brought there by the recording.
    placed = [row for row in rows if row['kind'] == 'push near']  # Made starts: the hand was put near the piece.
    count = lambda some, good: [sum(bool(good(row)) for row in some), len(some)]
    short = [row['along'] / row['start_left'] for row in near if not row['success'] and row['along'] > STROKE]
    return {'pushes from rest: succeed': count(rest, lambda row: row['success']), 'pushes from rest: ever low, near and behind': count(rest, lambda row: row['in_place_s'] > 0),
            "pushes from rest: on the goal's side when closest": count(rest, lambda row: row['at_closest']['angle'] > 90),
            f'pushes from rest: piece moved over {STROKE} mm toward the goal': count(rest, lambda row: row['along'] > STROKE),
            'pushes, hand placed near: succeed': count(placed, lambda row: row['success']), 'pushes brought near: succeed': count(near, lambda row: row['success']),
            f'pushes brought near: piece moved over {STROKE} mm toward the goal': count(near, lambda row: row['along'] > STROKE), 'pushes brought near, failed strokes: share of the way (middle)': float(np.median(short)) if short else None}


def grasps(report):
    n = report['from_rest']
    return {f'grasps from rest: {words}': [report[key], n] for words, key in (('within 3 mm', 'within_3_mm'), ('closing would have worked', 'closing_would_have_worked'), ('turned right', 'turned_right'), ('succeed', 'succeeded'))} | {'grasps from rest: turned right by chance': report['turned_right_by_chance'], 'grasps from rest: not studied (errors)': report['not_studied']}


def show(value):
    return '-' if value is None else f'{value[0]} of {value[1]}' if isinstance(value, list) else f'{value:.2f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('attempts', type=Path, nargs='+')
    parser.add_argument('--before', type=Path)
    parser.add_argument('--processes', type=int, default=14)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    attempts = [json.loads(line) for folder in args.attempts for line in (folder / 'attempts.jsonl').read_text().splitlines()]
    names = sorted({row['weights']['name'] for row in attempts})
    if len(names) != 1:
        sys.exit(f'attempts of several weights: {names}')
    run = lambda script, *more: subprocess.run([sys.executable, HERE / script, args.data, *more], check=True, stdout=subprocess.DEVNULL)
    commands, found = {row['command'] for row in attempts if row['motion']}, {}
    if 'grasp' in commands:
        run('check_grasps_from_rest.py', args.out / 'grasps', *args.attempts, '--processes', str(args.processes))
        found |= grasps(json.loads((args.out / 'grasps' / 'check.json').read_text()))
    if 'place' in commands:
        run('places_course.py', *args.attempts, '--out', args.out / 'places.json')
        found |= places(json.loads((args.out / 'places.json').read_text()))
    if 'push' in commands:
        run('pushes_course.py', *args.attempts, '--out', args.out / 'pushes.json', *(['--limits', args.before / 'pushes.json'] if args.before else []))
        found |= pushes(json.loads((args.out / 'pushes.json').read_text())['rows'])
    starts = {}
    for row in attempts:
        if row['motion']:
            start = json.dumps([row['command'], row['trajectory'], row['kind'], row['late'], row['seed']], sort_keys=True)
            if start in starts:
                sys.exit(f'two attempts from one start, pairs would not be clear: {start}')
            starts[start] = dict(attempt=row['attempt'], success=bool(row['success']))
    if 'place' in commands:
        off = {row['attempt']: row['error_last_held'] for row in json.loads((args.out / 'places.json').read_text()) if row['phase'] == 'place'}
        for start in starts.values():
            if start['attempt'] in off:
                start['off_mm'] = off[start['attempt']]
    (args.out / 'weights.json').write_text(json.dumps(dict(weights=names[0], attempts=[str(folder) for folder in args.attempts], found=found, starts=starts), indent=1))
    before = json.loads((args.before / 'weights.json').read_text()) if args.before else None
    print('weights', names[0], *(['against', before['weights'], '; same starts', len(set(starts) & set(before['starts'])), 'of', len(starts)] if before else []))
    for words, value in found.items():
        old = before['found'].get(words) if before else None
        p = fisher(*value, *old) if isinstance(value, list) and old else None
        print(f'{words}: {show(value)}' + (f'; before {show(old)}' if before else '') + (f'; p {p:.2g}' if p is not None else ''))
    if before:
        pairs = [(json.loads(start)[0], new, before['starts'][start]) for start, new in starts.items() if start in before['starts']]
        for command in sorted({command for command, _, _ in pairs}):
            some = [(new, old) for name, new, old in pairs if name == command]
            better, worse = sum(new['success'] > old['success'] for new, old in some), sum(new['success'] < old['success'] for new, old in some)
            print(f'same starts, {command}: {len(some)}; now succeeds {better}, now fails {worse}; p {sign(better, worse):.2g}')
            off = [(new['off_mm'], old['off_mm']) for new, old in some if 'off_mm' in new and 'off_mm' in old]
            if off:
                nearer, further = sum(new < old for new, old in off), sum(new > old for new, old in off)
                print(f'same starts, piece off the goal when last held: nearer {nearer}, further {further}; p {sign(nearer, further):.2g}; middle change {np.median([new - old for new, old in off]):+.1f} mm')


if __name__ == '__main__':
    main()
