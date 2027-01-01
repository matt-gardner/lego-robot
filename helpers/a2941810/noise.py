"""Two noises apart: seeds (paired: every set of weights has the same ones) and the drawn windows (resampled by pile). usage: noise.py BASE   Reads scores-4.json. CPU."""
import json
from pathlib import Path
import sys

import numpy as np

W = Path(__file__).parent
found, windows = json.loads((W / 'scores-4.json').read_text()), json.loads((W / 'score/windows.json').read_text())
base = sys.argv[1]
names = list(dict.fromkeys(k.split('/')[0] for k in found))
command, pile = np.array([w['command'] for w in windows]), np.array([w['trajectory'].split('/')[0] for w in windows])
seeds = lambda name: {int(k.split('/')[1]): v for k, v in found.items() if k.split('/')[0] == name}
rng = np.random.default_rng(0)
draws = []
for _ in range(4000):  # Whole piles, because the windows of one pile are not independent.
    some = rng.choice(np.unique(pile), len(np.unique(pile)))
    draws.append(np.array([(some == p).sum() for p in np.unique(pile)])[np.searchsorted(np.unique(pile), pile)])
draws = np.array(draws)


def mean(values, weights, own):
    return (values * weights * own).sum(-1) / np.maximum((weights * own).sum(-1), 1)


for name in names:
    s, b = seeds(name), seeds(base)
    both = sorted(set(s) & set(b))
    print(f'== {name}, seeds {sorted(s)}')
    for c in ('grasp', 'place', 'push', 'view'):
        own, one = command == c, np.ones(len(windows))
        each = [mean(np.array(s[i]['windows']), one, own) for i in sorted(s)]
        diff = np.mean([np.array(s[i]['windows']) - np.array(b[i]['windows']) for i in both], 0)
        by_seed = [mean(np.array(s[i]['windows']) - np.array(b[i]['windows']), one, own) for i in both]
        low, high = np.percentile(mean(diff, draws, own), [2.5, 97.5])
        print(f'   {c:6} {np.mean(each):.2f} (seeds {min(each):.2f} to {max(each):.2f}) | against {base}: {mean(diff, one, own):+.2f}, by seed', np.round(by_seed, 2).tolist(), f'| 95% over piles [{low:+.2f}, {high:+.2f}]')
    one = lambda rows, key: np.array([rows[i][key][1] for i in both])
    for key in ('steady', 'far', 'near'):
        print(f'   {key:6} after 1 s {one(s, key).mean():.2f}', one(s, key).tolist(), '| times' if key == 'steady' else '| more by', (one(s, key) / one(b, key) if key == 'steady' else one(s, key) - one(b, key)).round(2).tolist())
