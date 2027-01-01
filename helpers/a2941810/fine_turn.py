"""Is the worse fine turning of nearly right hands real? The 157 stored states (41 piles) x 8 noises of mix-3, 4, 5: every number with its range over piles, differences on the same states. CPU, small."""
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault('DRY', '1')
W = Path(__file__).parent
Z = {m: np.load(W / f'many-noise-{m}.npz') for m in ('mix2', 'mix3', 'mix4', 'mix5') if (W / f'many-noise-{m}.npz').exists()}
one = Z['mix5']
P = Path(os.environ['LEGO_PLANNER'])
pile_of = {}
for run in set(one['run'].tolist()):
    for line in open(P / 'other-commands' / run / 'attempts/attempts.jsonl'):
        r = json.loads(line)
        pile_of[run, r['attempt']] = r['pile']
piles = np.array([pile_of[a, b] for a, b in zip(one['run'].tolist(), one['attempt'].tolist())])
names, need = sorted(set(piles)), one['need']
rng = np.random.default_rng(0)
draws = [np.concatenate([np.flatnonzero(piles == p) for p in rng.choice(names, len(names))]) for _ in range(2000)]
turn = {m: np.degrees(z['plans'][:, :, -1, 4] - z['applied'][:, 4]) for m, z in Z.items()}  # [noise, state]
middle = {m: np.median(t, 0) for m, t in turn.items()}
slope = lambda x, i: np.dot(x[i], need[i]) / np.dot(need[i], need[i])
size = lambda x, i: np.abs(x[i]).mean()
well = np.abs(need) <= 5
print(len(need), 'states,', len(names), 'piles; need up to 5 deg:', int(well.sum()), '| size of the need, middle', np.median(np.abs(need)).round(1))
every = np.arange(len(need))
for m, x in middle.items():
    s, a = [slope(x, i) for i in draws], [size(x, i[well[i]]) for i in draws]
    print(f'{m}: slope {slope(x, every):.2f} ({np.percentile(s, 2.5):.2f} to {np.percentile(s, 97.5):.2f}) | turn of hands that need up to 5 deg {size(x, every[well]):.1f} deg ({np.percentile(a, 2.5):.1f} to {np.percentile(a, 97.5):.1f}) | spread between noises {np.median(turn[m].std(0)):.1f}')
for a, b in (('mix3', 'mix4'), ('mix4', 'mix5'), ('mix3', 'mix5')):
    d, e = [slope(middle[b], i) - slope(middle[a], i) for i in draws], [size(middle[b], i[well[i]]) - size(middle[a], i[well[i]]) for i in draws]
    print(f'{a} -> {b}: slope {np.mean(d):+.2f} ({np.percentile(d, 2.5):+.2f} to {np.percentile(d, 97.5):+.2f}), unneeded turn {np.mean(e):+.1f} ({np.percentile(e, 2.5):+.1f} to {np.percentile(e, 97.5):+.1f}) | same states turned alike, correlation {np.corrcoef(middle[a], middle[b])[0, 1]:.2f}')
x = middle['mix5']
worst = sorted(((np.abs(x[(piles == p) & well]).sum(), p, int(((piles == p) & well).sum())) for p in names), reverse=True)
print('unneeded turn of mix-5 by pile, share of the first 5 piles', round(sum(w[0] for w in worst[:5]) / sum(w[0] for w in worst), 2), [(p, n, round(s / max(n, 1), 1)) for s, p, n in worst[:5]])
print('direction of the unneeded turn (needs up to 5 deg): mean', x[well].mean().round(1), '| over 10 deg', int((np.abs(x[well]) > 10).sum()), 'of', int(well.sum()))
