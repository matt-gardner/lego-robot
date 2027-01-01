"""Tables of the content audit. usage: audit_table.py AUDIT_DIR [--conflicts OUT.json]

CONFLICTS   Two decisions look alike in numbers if every joint is within 3 degrees (jaws 5), its change over the last 0.1 s within 1 degree, the last order within 3, the direction to the piece within 3 degrees and
            its apparent size within .05 in every number. Their answers differ clearly if the jaws face over 30 degrees apart at the end of the plan (both hands upright), or one shuts within 0.5 s and the other
            does not within 1 s, or the hands are over 25 mm apart after 1.67 s.
SHORTCUTS   Kernel ridge regression on piles not used for the fit, balanced share right: turn left / right / stay, shut within 0.5 s or not, down (over 5 mm in 0.5 s) or not; from arm and history alone,
            with the piece's direction and size, and with the true way to the nearest fitting grasp.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

UPRIGHT = 35.
LOOKING = ('grasp-mirror-near', 'grasp-mirror-far', 'grasp-from-rest-near', 'grasp-closing')
wrap = lambda a: (np.asarray(a) + 90.) % 180. - 90.


def family(name):
    for start, words in (('grasp-mirror-near', 'mirror near'), ('grasp-mirror-far', 'mirror far'), ('grasp-from-rest-near', 'from rest near'), ('grasp-from-rest-far', 'from rest far'), ('grasp-closing', 'closing'),
                         ('grasp-near', 'near'), ('ordinary', 'ordinary recordings')):
        if name.startswith(start):
            return words
    return 'close now' if 'close-now' in name else 'same state' if 'same-state' in name else 'attempts'


def numbers(row):
    now, before = np.degrees(row['history'][3]), np.degrees(row['history'][0])
    return np.r_[now[:5] / 3, now[5] / 5, (now - before) / 1., np.degrees(row['order'][:5]) / 3, np.degrees(row['order'][5]) / 5, np.array(row['sight'])[[0, 1, 5]] / np.radians(3), np.array(row['sight'])[[2, 3, 4, 6, 7, 8]] / .05]


def differ(a, b):
    """In what two answers differ clearly, or ''."""
    if a['held'] != b['held']:
        return 'lift or not'
    if a['tilt_end'] < UPRIGHT and b['tilt_end'] < UPRIGHT and abs(wrap(a['facing_end'] - b['facing_end'])) > 30:
        return 'turn'
    soon, late = sorted((99 if a['shuts'] is None else a['shuts'], 99 if b['shuts'] is None else b['shuts']))
    if not a['held'] and soon <= 15 and late > 30:
        return 'close or not'
    if np.linalg.norm(np.subtract(a['way_end'], b['way_end'])) > 25:
        return 'place'
    return ''


def conflicts(rows, out):
    points, tree_rows = np.array([numbers(row) for row in rows]), rows
    pairs = cKDTree(points).query_pairs(1., p=np.inf, output_type='ndarray')
    partners, against, found = defaultdict(set), defaultdict(Counter), []
    for i, j in pairs:
        a, b = rows[i], rows[j]
        if a['id'] == b['id']:
            continue
        partners[i].add(j)
        partners[j].add(i)
        if why := differ(a, b):
            against[i][why] += 1
            against[j][why] += 1
            found.append(dict(why=why, a=int(i), b=int(j), same_pile=a['pile'] == b['pile'], same_piece=a['pile'] == b['pile'] and a['target'] == b['target'], one_scene=a.get('group') is not None and a.get('group') == b.get('group'),
                              apart=float(np.abs(points[i] - points[j]).max()), truth_apart=None if not a['truth'] or not b['truth'] else float(abs(wrap(a['truth']['turn'] - b['truth']['turn'])))))
    print('\nCONFLICTS: decisions with a look-alike in the numbers, and with one whose answer clearly differs (share of all decisions of the set)')
    print(f"{'':<52} decisions  look-alike  differs                     in most of its look-alikes")
    for label in (family, lambda name: name):
        for name in sorted({label(row['set']) for row in rows}):
            some = [i for i, row in enumerate(rows) if label(row['set']) == name]
            if label is not family and (len(some) < 60 or name.startswith('ordinary')):
                continue
            bad, words = [i for i in some if against[i]], Counter()
            for i in bad:
                words.update(against[i].keys())
            print(f"{name:<52} {len(some):>7}  {np.mean([bool(partners[i]) for i in some]):>8.0%}  {len(bad):>5} {len(bad) / len(some):6.1%}  {dict(words)}  {np.mean([sum(against[i].values()) > len(partners[i]) / 2 for i in some]):.1%}")
        print()
    if found:
        print('pairs that differ:', len(found), dict(Counter(row['why'] for row in found)), '; same piece of the same pile', sum(row['same_piece'] for row in found), '; lies of one scene', sum(row['one_scene'] for row in found),
              '; true way to turn over 20 degrees apart', sum((row['truth_apart'] or 0) > 20 for row in found))
    if out:
        out.write_text(json.dumps([dict(row, a=dict(set=rows[row['a']]['set'], folder_name=rows[row['a']]['folder_name'], tick=rows[row['a']]['tick']), b=dict(set=rows[row['b']]['set'], folder_name=rows[row['b']]['folder_name'], tick=rows[row['b']]['tick'])) for row in found]))


def guess(x, labels, piles, seed=0):
    """Balanced share right of a kernel ridge classifier on piles it has not seen."""
    names = np.random.default_rng(seed).permutation(np.unique(piles))
    part = {name: i % 5 for i, name in enumerate(names)}
    part = np.array([part[p] for p in piles])
    kinds, said = np.unique(labels), np.empty(len(labels), labels.dtype)
    if len(kinds) < 2 or min(np.mean(labels == kind) for kind in kinds) < .02:
        return None
    wanted = (labels[:, None] == kinds).astype(float)
    weight = 1 / wanted.mean(0)[wanted.argmax(1)]
    for judged in range(5):
        inside = part != judged
        z = (x - x[inside].mean(0)) / (x[inside].std(0) + 1e-9)
        a, b = z[inside], z[~inside]
        d = lambda p, q: np.maximum((p ** 2).sum(1)[:, None] + (q ** 2).sum(1) - 2 * p @ q.T, 0) / x.shape[1]
        k = np.exp(-d(a, a) / 2)
        fit = np.linalg.solve(k + np.diag(.05 / weight[inside]) * weight.mean(), wanted[inside] - wanted.mean(0))
        said[~inside] = kinds[(np.exp(-d(b, a) / 2) @ fit + wanted.mean(0)).argmax(1)]
    return float(np.mean([np.mean(said[labels == kind] == kind) for kind in kinds]))


def shortcuts(rows):
    print('\nSHORTCUTS: balanced share guessed right on other piles; from arm and history | with direction and size of the piece | with the true way to the nearest grasp. Chance: 33% for the turn, 50% for the others')
    rng = np.random.default_rng(1)
    for name in ('attempts', 'same state', 'near', 'mirror near', 'mirror far', 'from rest near', 'from rest far', 'closing', 'close now', 'ordinary recordings'):
        some = [row for row in rows if family(row['set']) == name and row['truth']]
        some = [some[k] for k in rng.permutation(len(some))[:2500]]
        if len(some) < 100:
            continue
        piles = np.array([row['pile'] for row in some])
        arm = np.array([np.r_[np.degrees(row['history'][3]), np.degrees(row['history'][3]) - np.degrees(row['history'][0]), np.degrees(row['order'])] for row in some])
        seen = np.c_[arm, [row['sight'] for row in some]]
        true = np.c_[seen, [[np.sin(np.radians(2 * row['truth']['turn'])), np.cos(np.radians(2 * row['truth']['turn'])), row['truth']['turn'], row['truth']['level'], row['truth']['high']] for row in some]]
        turned = np.array([wrap(row['facing_end'] - row['facing']) for row in some])
        upright = np.array([row['tilt'] < UPRIGHT and row['tilt_end'] < UPRIGHT for row in some])
        way = np.where(np.abs(turned) < 10, 'stay', np.where(turned > 0, 'left', 'right'))
        closes = np.array(['shut' if row['shuts'] is not None and row['shuts'] <= 15 else 'not' for row in some])
        down = np.array(['down' if row['way_half'][2] < -5 else 'not' for row in some])
        words = []
        for what, labels, mask in (('turn', way, upright), ('shut', closes, np.ones(len(some), bool)), ('down', down, np.ones(len(some), bool))):
            values = [guess(x[mask], labels[mask], piles[mask]) if mask.sum() > 80 else None for x in (arm, seen, true)]
            balance = ' '.join(f'{kind} {n / mask.sum():.0%}' for kind, n in sorted(Counter(labels[mask]).items()))
            words.append(f"{what}: {' | '.join('  - ' if v is None else f'{v:4.0%}' for v in values)}  ({balance})")
        print(f'{name:<20} {len(some):>5}  ' + '   '.join(words))


def manners(rows):
    rows = [row for row in rows if row.get('manners')]
    print('\nMANNERS: share of recordings; middle values')
    print(f"{'':<52}     n | closes out of place | comes down early | slides > 5 mm | pause > 0.3 s | detour > 1.5 | rises > 15 mm | peak mm/s 50/95% | step 95% | closes after s")
    for label in (family, lambda name: name):
        for name in sorted({label(row['set']) for row in rows}):
            m = [row['manners'] for row in rows if label(row['set']) == name]
            if label is not family and (len(m) < 60 or name.startswith('ordinary')):
                continue
            share = lambda test: f'{np.mean([bool(test(x)) for x in m]):6.1%}'
            out = lambda x: x['off_level'] is None or x['off_level'] > 4 or abs(x['off_high']) > 4 or x['off_turn'] > 10
            early = lambda x: 'low_turn' in x and (x['low_turn'] > 10 or x['low_level'] > 8)
            peak, step = [x['peak'] for x in m], [x['step'] for x in m]
            print(f"{name:<52} {len(m):>5} | {share(out):>12}        | {share(early):>10}       | {share(lambda x: x['slides'] > 5):>8}      | {share(lambda x: x['pause'] > .3):>8}      | {share(lambda x: (x['detour'] or 0) > 1.5):>8}     | {share(lambda x: x['rise'] > 15):>8}      | {np.median(peak):4.0f} {np.percentile(peak, 95):5.0f}       | {np.percentile(step, 95):5.1f}   | {np.median([x['closes_s'] for x in m]):.1f}")
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--conflicts', type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for name in ('ordinary', 'corrections') if (args.folder / f'{name}.jsonl').exists() for line in (args.folder / f'{name}.jsonl').read_text().splitlines()]
    bad = [row for row in rows if 'error' in row]
    rows = [row for row in rows if 'error' not in row]
    print(len({row['id'] for row in rows}), 'recordings,', len(rows), 'decisions; errors', len(bad), dict(Counter((row['set'], row['error'][-60:]) for row in bad)))
    print('no fitting grasp near:', sum(not row['truth'] for row in rows))
    manners(rows)
    shortcuts(rows)
    conflicts(rows, args.conflicts)


if __name__ == '__main__':
    main()
