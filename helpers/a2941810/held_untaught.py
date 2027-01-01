"""The distance check on pieces that NO lesson or recording ever had as target, and the range of a CHANGE of the pair number (262ce8a1, Jan 1). CPU. usage: held_untaught.py OLD NEW (held-NAME.json)"""
import json
import os
from pathlib import Path
import sys

import numpy as np

W, P, R = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT']) / 'data'
piece, about = {}, {}
for f in ('rulers', 'EVALUATION-ONLY-distance-sets', 'sets'):
    for r in map(json.loads, (P / f'work/sight-sets/{f}.jsonl').read_text().splitlines()):
        about.setdefault(r['trajectory'], {}).update({k: v for k, v in r.items() if v is not None})
        if f.startswith('EVAL'):
            piece[r['trajectory']] = r['trajectory'].split('/')[0], r['piece']
for own in json.loads((W / 'held-sets.json').read_text())['lines'].values():
    for r in own:
        about.setdefault(r['trajectory'], {}).update({k: v for k, v in r.items() if v is not None})
        piece[r['trajectory']] = r['trajectory'].split('/')[0], r['target']
piles, taught = {p for p, _ in piece.values()}, set()
for name in (f"corrections/{os.environ['CORRECTIONS']}", 'sft-audited-20261226'):
    report = sorted((R / name).glob('**/revisions/*/*.json'), key=lambda f: f.stat().st_mtime)[-1]
    for r in json.loads(report.read_text())['recordings'].values():
        if r['trajectory'].split('/')[0] in piles:
            f = next(b / r['trajectory'] / 'trajectory.json' for b in (R / name / 'trajectories', R / 'trajectories', report.parents[3] / 'trajectories') if (b / r['trajectory'] / 'trajectory.json').exists())
            taught.add((r['trajectory'].split('/')[0], json.loads(f.read_text())['command'].get('target_index')))
fresh = json.loads((R.parent / 'outputs/loop-1/fresh.json').read_text())
target = {r['trajectory']: r.get('target') for own in ('', '-held') for r in map(json.loads, (P / f'loop/answered{own}.jsonl').read_text().splitlines())}
taught |= {(t.split('/')[0], target.get(t)) for rid, n in fresh['drawn'].items() if n for t in [fresh['about'][rid]['trajectory']]}
old, new = ({(r['name'], r['frame']): r for r in json.loads((W / f'held-{n}.json').read_text())} for n in sys.argv[1:3])
held = json.loads((W / 'held-sets.json').read_text())
print('held-sets.json: piles', len(held['piles']), '| all measured piles in it', piles <= set(held['piles']), '| pieces', len(set(piece.values())), 'of these taught in some way', len(set(piece.values()) & taught))
rng = np.random.default_rng(0)


def slope(rows, field):
    top = bottom = 0
    for s in {r['set'] for r in rows}:
        own = [r for r in rows if r['set'] == s]
        x, y = np.array([r['depth'] for r in own]), np.array([r[field] for r in own])
        top, bottom = top + ((x - x.mean()) * y).sum(), bottom + ((x - x.mean()) ** 2).sum()
    return top / bottom


for title, keep in (('all', lambda k: True), ('pieces never taught', lambda k: piece[k[0]] not in taught), ('pieces taught in another lesson', lambda k: piece[k[0]] in taught)):
    a, b = [old[k] for k in old if keep(k)], [new[k] for k in old if keep(k)]
    far = [(x, y) for x, y in zip(a, b) if x['depth'] > 95]
    near = lambda i: np.mean([abs(p[i]['alone'] - p[i]['depth']) <= 10 for p in far])
    print(f"{title}: {len({r['set'] for r in a})} sets, {len(a)} moments | slope without plan {slope(a, 'alone'):.2f} -> {slope(b, 'alone'):.2f} | beyond 95 mm ({len(far)}) within 10 mm {near(0):.0%} -> {near(1):.0%}")
first = {}
for name, frame in sorted(old):
    first.setdefault(name, (name, frame))
keys = [k for k in first.values() if about[k[0]].get('piece_px') and about[k[0]].get('across_mm')]
clear = lambda a: max(a.get('studs_clear') or 0, a.get('tubes_clear') or 0) >= 2
found = []
for i, a in enumerate(keys):
    for c in keys[i + 1:]:
        n, f = sorted((a, c), key=lambda k: old[k]['depth'])
        x, y = about[n[0]], about[f[0]]
        if old[n]['set'] != old[f]['set'] and old[f]['depth'] - old[n]['depth'] >= 18 and abs(np.log(x['piece_px'] / y['piece_px'])) < np.log(1.25) and y['across_mm'] >= 1.25 * x['across_mm']:
            found.append((old[n]['set'], old[f]['set'], old[f]['depth'] - old[n]['depth'], old[f]['alone'] - old[n]['alone'], new[f]['alone'] - new[n]['alone'], clear(x) and clear(y)))
sets = sorted({old[k]['set'] for k in keys})
true, one, two, ruler = (np.array([f[i] for f in found]) for i in (2, 3, 4, 5))


def change(w):
    each = lambda m: ((two - one) * w * m).sum() / (true * w * m).sum()
    return each(np.ones(len(w))), each(ruler), each(~ruler), each(ruler) - each(~ruler)


many = []
for _ in range(2000):
    c = dict(zip(*np.unique(rng.choice(sets, len(sets)), return_counts=True)))
    w = np.array([c.get(f[0], 0) * c.get(f[1], 0) for f in found], float)
    if (w * ruler).sum() and (w * ~ruler).sum():
        many.append(change(w))
for title, value, spread in zip(('all', 'ruler on both', 'not on both', 'ruler minus not'), change(np.ones(len(found))), np.array(many).T):
    print(f'pairs, CHANGE {title}: {value:+.3f}, 95% {np.percentile(spread, 2.5):+.3f} to {np.percentile(spread, 97.5):+.3f}')
