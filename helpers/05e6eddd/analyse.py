"""Audit of corrections: conflicts, shortcuts, visibility, manners. usage: analyse.py DIR OUT.json. Reads what extract.py wrote."""
from collections import Counter, defaultdict
import json
import pickle
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

FAMILIES = [('place-twins/empty', 'P1 pairs lost/held'), ('place-twins/goal', 'P2 pairs at/beside goal'), ('close-goals', 'P3 close goals'), ('now-close', 'P3 close goals'), ('lowering', 'P4 lowering'), ('now-lower', 'P4 lowering'),
            ('hanging', 'P5 hanging'), ('near-goal', 'P6 near goal, attempts'), ('held-still', 'P5 hanging'), ('near-standing/places', 'P7 places early'), ('early-place', 'P7 places early'), ('early/place', 'P7 places early'), ('far-places', 'P7 places early'), ('round-2-far/places', 'P7 places early'),
            ('opposite-goals', 'U1 opposite goals'), ('mid-stroke', 'U2 mid stroke'), ('near-push', 'U3 near push'), ('near-standing/push', 'U3 near push'), ('early-push', 'U4 pushes early'), ('early/push', 'U4 pushes early'), ('far-push', 'U4 pushes early'), ('round-2-far/push', 'U4 pushes early')]


def family(r):
    for part, name in FAMILIES:
        if part in r['folder'].split('/trajectories/')[0]:
            return name
    return {'place': 'P8 places, attempts', 'push': 'U5 pushes, attempts', 'view': 'V1 views', 'grasp': 'G1 grasps'}[r['command']]


def load(folder):
    rows = [r for p in sorted(Path(folder).glob('*.pkl')) for r in pickle.loads(p.read_bytes())]
    bad = [r for r in rows if 'error' in r]
    rows = [r for r in rows if 'error' not in r]
    for r in rows:
        r['family'] = family(r) if 'corrections' in str(folder) else 'ordinary ' + r['command']
        h, p = r['hands'], r['plan']
        r['way'] = (h[:, :3] - h[0, :3]) * 1e3  # Every 1/6 s.
        r['jaw'] = np.degrees(p[:, 5] - r['applied'][-1, 5])
        r['opens'] = bool((r['jaw'] > 12).any())
        r['opens_soon'] = bool((r['jaw'][:16] > 6).any())
        r['up'] = float(r['way'][:, 2].max())
        r['down'] = float(-r['way'][:, 2].min())
    return rows, bad


def seen(r):
    """What the model gets apart from the picture, each divided by what counts as looking the same."""
    q, a = np.degrees(r['q']), np.degrees(r['applied'])
    parts = [q[-1] / 4, (a[-1] - q[-1]) / 4, (q[-1] - q[0]) / 3, r['sight'] / .06]
    if r['goal'] is not None:
        parts.append(r['goal_sight'] / .06)
    return np.concatenate(parts)


def differ(a, b):
    """Why two answers are clearly different, or None."""
    if a['opens'] != b['opens'] and abs(a['jaw'][-1] - b['jaw'][-1]) > 20:
        return 'jaws'
    for i in (3, 6, 10):  # After 0.5, 1 and 1.7 s.
        x, y = a['way'][i], b['way'][i]
        if x[2] * y[2] < 0 and abs(x[2] - y[2]) > 25 and min(abs(x[2]), abs(y[2])) > 6:
            return 'up against down'
        m, n = np.linalg.norm(x[:2]), np.linalg.norm(y[:2])
        if min(m, n) > 12 and x[:2] @ y[:2] < .5 * m * n:
            return 'direction'
    return None


def conflicts(rows, out):
    for command in ('place', 'push', 'view'):
        some = [r for r in rows if r['command'] == command]
        if len(some) < 10:
            continue
        points = np.array([seen(r) for r in some])
        pairs = cKDTree(points).query_pairs(1., p=np.inf)
        why, hit, near, cross, examples = Counter(), defaultdict(set), defaultdict(set), Counter(), []
        for i, j in pairs:
            a, b = some[i], some[j]
            near[a['family']].add(i)
            near[b['family']].add(j)
            reason = differ(a, b)
            if reason:
                same_piece = np.linalg.norm(a['piece_in_hand'] - b['piece_in_hand']) < .004 and np.degrees(np.arccos(np.clip((np.trace(a['piece_turn'].reshape(3, 3).T @ b['piece_turn'].reshape(3, 3)) - 1) / 2, -1, 1))) < 12
                told = a.get('twin') and a.get('twin') == b.get('twin')
                kind = 'twin made on purpose' if told else 'piece lies the same way' if same_piece else 'piece lies otherwise (picture tells)'
                why[reason, kind] += 1
                if kind == 'piece lies the same way':
                    hit[a['family']].add(i)
                    hit[b['family']].add(j)
                    cross[tuple(sorted((a['family'], b['family'])))] += 1
                examples.append((kind, reason, a['id'], b['id'], a['kind'], b['kind'], float(np.abs(points[i] - points[j]).max())))
        print(f'\nCONFLICTS {command}: {len(some)} decisions, {len(pairs)} pairs that look the same, {sum(why.values())} of them answered differently', dict(why))
        for name in sorted({r['family'] for r in some}):
            n = sum(r['family'] == name for r in some)
            print(f'   {name:28s} {n:5d} decisions, {len(near[name]):5d} with a double, {len(hit[name]):4d} in real conflict = {100 * len(hit[name]) / n:.1f} %')
        print('   between', cross.most_common(8))
        out['conflicts ' + command] = examples


def guess(rows, label, name, groups):
    x, y, g = np.array([seen(r) for r in rows]), np.array([label(r) for r in rows]), np.array([r['pile'] for r in rows])
    counts = Counter(y.tolist())
    if len(counts) < 2 or min(counts.values()) < 15:
        print(f'   {name:60s} {dict(counts)}: too one-sided to test')
        return
    right = np.empty(len(y), y.dtype)
    for train, test in GroupKFold(5).split(x, y, g):
        right[test] = HistGradientBoostingClassifier(max_iter=150, class_weight='balanced', random_state=0).fit(x[train], y[train]).predict(x[test])
    print(f'   {name:60s} {dict(counts)}  guessed without the picture: {100 * balanced_accuracy_score(y, right):.0f} % (chance {100 / len(counts):.0f})')


def direction(r):
    """Way of the hand in the first second seen from the arm: toward or away from the base, left or right, or up."""
    w = r['way'][6]
    if abs(w[2]) > np.linalg.norm(w[:2]):
        return 'up' if w[2] > 0 else 'down'
    a = np.arctan2(r['hands'][0, 1], r['hands'][0, 0])
    out, left = w[0] * np.cos(a) + w[1] * np.sin(a), -w[0] * np.sin(a) + w[1] * np.cos(a)
    return ('out' if out > 0 else 'in') if abs(out) > abs(left) else ('left' if left > 0 else 'right')


def shortcuts(rows):
    print('\nSHORTCUTS: how well the answer is guessed from arm, box, goal and history alone (5 parts by pile)')
    by = lambda *names: [r for r in rows if r['family'].startswith(names)]
    place, push = [r for r in rows if r['command'] == 'place'], [r for r in rows if r['command'] == 'push']
    pairs = by('P1')
    guess(pairs, lambda r: 'held' if str(r['made']).startswith('holds') else 'lost', 'P1 piece lost or held', None)
    guess(pairs, lambda r: r['opens_soon'], 'P1 jaws open within 0.5 s', None)
    guess(by('P2'), lambda r: r['opens'], 'P2 let go or not within 1.7 s', None)
    held = [r for r in place if r['stage'] in ('holding', 'gripped')]
    guess(held, lambda r: r['opens'], 'all places with the piece in the jaws: let go within 1.7 s', None)
    guess(place, lambda r: r['opens'], 'all places: jaws open within 1.7 s', None)
    guess(place, lambda r: r['up'] > 15, 'all places: rise over 15 mm within 1.7 s', None)
    near = [r for r in push if r['stage'] != 'on the way']
    guess(near, lambda r: r['up'] > 15, 'pushes near the piece: lift over 15 mm within 1.7 s', None)
    guess(near, lambda r: r['kind'] == 'go on', 'pushes near the piece: go on or go back', None)
    guess(near, direction, 'pushes near the piece: direction in the first second', None)
    guess([r for r in push if r['stage'] == 'on the way'], direction, 'pushes on the way: direction in the first second', None)
    for name, some in (('places, piece in the jaws', held), ('pushes near', near)):
        print('   balance', name, Counter(r['kind'] for r in some).most_common(9), 'direction', Counter(direction(r) for r in some).most_common())


def visible(rows):
    print('\nVISIBLE: pixels of the target of 76,800 at the decision')
    groups = defaultdict(list)
    for r in rows:
        groups[r['family'], r.get('made') if r['family'].startswith(('P1', 'P2')) else '', r['stage'] or ''].append(r)
        groups[r['family'], 'ALL', ''].append(r)
    for key, some in sorted(groups.items(), key=str):
        p, bare = np.array([r['pixels'] for r in some]), np.array([r['pixels_bare'] for r in some])
        if len(some) >= 10:
            print(f"   {key[0]:28s} {str(key[1]):14s} {key[2]:16s} {len(some):5d}  middle {np.median(p):6.0f}  none {100 * (p == 0).mean():4.0f} %  under 30: {100 * (p < 30).mean():4.0f} %  hidden by the own hand (under half of it left): {100 * ((bare > 30) & (p < bare / 2)).mean():3.0f} %")


def manners(rows, limits):
    print('\nMANNERS, share of decisions; speed limit = fastest 1 % of ordinary recordings', limits)
    for name in sorted({r['family'] for r in rows}):
        some = [r for r in rows if r['family'] == name]
        command = some[0]['command']
        share = lambda f: (lambda v: f'{sum(v)}/{len(v)} = {100 * np.mean(v):.1f} %' if len(v) else '-')([bool(f(r)) for r in some])
        text = [f'speed {share(lambda r: "speed" in r and r["speed"][2] > limits.get(command, (9, 9))[0])}', f'joint speed {share(lambda r: "joint_speed" in r and r["joint_speed"][:5].max() > limits.get(command, (9, 9))[1])}', f'over 15 deg behind {share(lambda r: max(abs(x["worst"]) for x in r["lag"]) > 15)}']
        if command == 'place':
            let = [r for r in some if r.get('release_off_mm') is not None]
            text += [f'let go over 10 mm from the goal {sum(r["release_off_mm"] > 10 for r in let)}/{len(let)}', f'over 8 mm {sum(r["release_off_mm"] > 8 for r in let)}', f'let go over 5 mm above the table {sum(r["release_up_mm"] > 5 for r in let)}', f'more than one release {sum(r["releases"] > 1 for r in let)}']
        if command == 'push':
            text += [f'something on top {share(lambda r: r["covered"] > 0)}', f'strokes over 3 {share(lambda r: (r["outcome"].get("strokes") or 0) > 3)}', f'lifts {share(lambda r: (r["outcome"].get("lifts") or 0) > 0)}',
                     f'near, table, first 1.7 s lifts over 15 mm {sum(r["up"] > 15 and r["stage"] in ("near", "touching") for r in some)}']
        print(f'   {name:28s} {len(some):5d}', '; '.join(text))


def main():
    rows, bad = load(sys.argv[1])
    print(len(rows), 'decisions,', len(bad), 'unreadable', [b['error'] for b in bad[:3]])
    print(Counter(r['family'] for r in rows))
    out, limits = {}, {}
    ordinary = Path('/tmp/audit/recordings')
    if ordinary.is_dir():
        for r in load(ordinary)[0]:
            if 'speed' in r:
                limits.setdefault(r['command'], []).append((r['speed'][2], r['joint_speed'][:5].max()))
        limits = {c: tuple(np.quantile(np.array(v), .99, axis=0).round(3).tolist()) for c, v in limits.items()}
    conflicts(rows, out)
    if 'corrections' in sys.argv[1]:
        shortcuts(rows)
    visible(rows)
    manners(rows, limits)
    Path(sys.argv[2]).write_text(json.dumps(out))


if __name__ == '__main__':
    main()
