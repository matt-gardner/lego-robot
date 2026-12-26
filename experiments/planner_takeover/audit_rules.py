"""The drop rules, fixed before the measurement, applied to the audit rows. usage: audit_rules.py AUDIT_DIR [--drop OUT.json] [--unexplained OUT.json]

MANNERS    A recording goes if it closes over 4 mm or 10 degrees out of place, or comes down (first within 10 mm of the closing height) with over 10 degrees or 8 mm still to go; a set goes if that is over 25%.
           "no grasp known" is counted apart: the ruler knows no fitting grasp there, although the recording lifted the piece.
CLOSING    Do the jaws BEGIN to close within 0.5 s, guessed from arm and history alone on other piles. For all decisions; without jaws that were told to shut before, because they stay shut; and of these only hands that stand.
CONFLICTS  Pairs that look alike in numbers and answer differently, without those whose piece lies truly differently (nearest fitting grasp over 20 degrees apart), which the picture tells apart.
           "choice": of those left, both hands close where a grasp fits. Shares are of decisions, and of look-alike pairs, because a set with many look-alikes finds more of everything.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from audit_table import differ, family, guess, numbers, wrap

EXPLAINED = 20.


def fits(row):
    m = row.get('manners')
    return m and m['off_level'] is not None and m['off_level'] <= 4 and abs(m['off_high']) <= 4 and m['off_turn'] <= 10


def faults(row):
    m, found = row['manners'], []
    if m['off_level'] is None:
        found.append('no grasp known')
    elif m['off_level'] > 4 or abs(m['off_high']) > 4 or m['off_turn'] > 10:
        found.append('closes out of place')
    if 'low_turn' in m and (m['low_turn'] > 10 or m['low_level'] > 8):
        found.append('comes down early')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--final', type=Path, help='a list of recordings; corrections not in it are left out')
    parser.add_argument('--drop', type=Path)
    parser.add_argument('--without', type=Path, help='conflicts only among recordings that this file of --drop does not name')
    parser.add_argument('--unexplained', type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for name in ('ordinary', 'corrections') for line in (args.folder / f'{name}.jsonl').read_text().splitlines()]
    rows = [row for row in rows if 'error' not in row]
    if args.final:
        kept = {Path(job['folder']).name for job in json.loads(args.final.read_text())}
        rows = [row for row in rows if row['set'].startswith('ordinary') or row['folder_name'] in kept]
    sets = sorted({row['set'] for row in rows})
    first = {row['folder_name']: row for row in rows if row.get('manners')}
    for row in rows:  # Manners and the moment the jaws begin to close belong to the whole recording; only its first row holds them.
        if whole := first.get(row['folder_name']):
            row['fits'] = fits(whole)
            row['closes'] = whole['manners']['closes_s'] - (row['tick'] - whole['tick']) * .002
        row['free'] = 'closes' in row and row['shuts'] != 0  # The jaws have not been told to shut yet.

    print('MANNERS')
    print(f"{'':<52}     n  out of place  down early  either (rule)  | no grasp known")
    drop = {}
    for name in sets:
        some = [row for row in rows if row['set'] == name and row.get('manners')]
        found = {row['folder_name']: faults(row) for row in some}
        count = Counter(word for words in found.values() for word in words)
        bad = {key: words for key, words in found.items() if set(words) - {'no grasp known'}}
        drop[name] = bad
        share = len(bad) / max(1, len(some))
        if len(some) >= 20:
            print(f"{name:<52} {len(some):>5}  {count['closes out of place']:>5}         {count['comes down early']:>5}       {len(bad):>5} {share:6.1%} {'OVER 25%' if share > .25 else '        '} | {count['no grasp known']}")
    fixes = [name for name in sets if not name.startswith('ordinary')]
    print('all corrections: single recordings the rule takes out', sum(len(drop[name]) for name in fixes))
    if args.drop:
        args.drop.write_text(json.dumps(drop))

    print('\nCLOSING within 0.5 s or not: balanced share right from arm and history alone; chance 50%')
    rng = np.random.default_rng(1)
    speed = lambda row: float(np.degrees(np.abs(np.subtract(row['history'][3], row['history'][0]))[:5].max()))
    for words in ('attempts', 'same state', 'near', 'mirror near', 'mirror far', 'closing', 'closing and close now', 'all corrections'):
        chosen = {'closing and close now': ('closing', 'close now')}.get(words, (words,))
        for what, test in (('all, shut jaws too', lambda row: True), ('jaws not shut', lambda row: row['free']), ('jaws not shut, hand still', lambda row: row['free'] and speed(row) < .5)):
            some = [row for row in rows if not row['set'].startswith('ordinary') and row['truth'] and (words == 'all corrections' or family(row['set']) in chosen) and test(row)]
            some = [some[k] for k in rng.permutation(len(some))[:3500]]
            labels = np.array(['shut' if row['shuts'] == 0 or row['free'] and row['closes'] <= .5 else 'not' for row in some])
            arm = np.array([np.r_[np.degrees(row['history'][3]), np.degrees(row['history'][3]) - np.degrees(row['history'][0]), np.degrees(row['order'])] for row in some])
            true = np.c_[arm, [[abs(row['truth']['turn']), row['truth']['level'], row['truth']['high']] for row in some]]
            right = [guess(x, labels, np.array([row['pile'] for row in some])) if len(some) > 80 else None for x in (arm, true)]
            print(f"  {words:<22} {what:<26} n {len(some):>5}  closes {int((labels == 'shut').sum()):>5}  guessed from the arm {'  -' if right[0] is None else f'{right[0]:.0%}'}, with the true way to the grasp {'  -' if right[1] is None else f'{right[1]:.0%}'}")

    print('\nCONFLICTS, those that the lie of the piece does not explain')
    if args.without:
        gone = {key for some in json.loads(args.without.read_text()).values() for key in some}
        rows = [row for row in rows if row['folder_name'] not in gone]
        print('without the', len(gone), 'recordings that the manners rule takes out')
    points = np.array([numbers(row) for row in rows])
    near, against, choice, left = defaultdict(set), defaultdict(set), defaultdict(set), []
    alike, clash = Counter(), Counter()
    for i, j in cKDTree(points).query_pairs(1., p=np.inf, output_type='ndarray'):
        a, b = rows[i], rows[j]
        if a['id'] == b['id'] or not a['truth'] or not b['truth'] or abs(wrap(a['truth']['turn'] - b['truth']['turn'])) > EXPLAINED:
            continue
        near[i].add(b['id']), near[j].add(a['id'])
        alike.update({a['set'], b['set']})
        why = differ(dict(a, shuts=None), dict(b, shuts=None))
        if not why and a['free'] and b['free'] and min(a['closes'], b['closes']) <= .5 and max(a['closes'], b['closes']) > 1:
            why = 'close or not'
        if why:
            clash.update({a['set'], b['set']})
            both = a.get('fits') and b.get('fits') and why != 'close or not'
            (choice if both else against)[i].add(b['id']), (choice if both else against)[j].add(a['id'])
            left.append(dict(why=why, choice=bool(both), a=a['folder_name'], b=b['folder_name'], sets=[a['set'], b['set']], ticks=[a['tick'], b['tick']], same_piece=a['pile'] == b['pile'] and a['target'] == b['target']))
    print(f"{'':<52}     n  look-alike  differs: choice  other | of its look-alike pairs differ | recordings with 'other'")
    for name in sets:
        some = [i for i, row in enumerate(rows) if row['set'] == name]
        ids = {rows[i]['id'] for i in some}
        other = {rows[i]['id'] for i in some if against[i]}
        if len(some) >= 60:
            print(f"{name:<52} {len(some):>5}  {np.mean([bool(near[i]) for i in some]):6.1%}      {np.mean([bool(choice[i]) for i in some]):6.1%}  {np.mean([bool(against[i]) for i in some]):6.1%} | {clash[name] / max(1, alike[name]):6.1%} of {alike[name]:>6} | {len(other) / len(ids):6.1%}")
    print('pairs left', len(left), Counter((row['why'], 'choice' if row['choice'] else 'other') for row in left))
    if args.unexplained:
        args.unexplained.write_text(json.dumps(left))


if __name__ == '__main__':
    main()
