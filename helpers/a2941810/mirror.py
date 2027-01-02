"""A control for nft_big.py: the weights as far on the OTHER side of weights-10. What was learned changes its sign there; what any movement of that size does (tries that failed lie in states that react more) stays.
learned = (gap there and back) / 2, side effect = their mean. Thought of after the result was seen (Jan 2 03:46Z), so it can only take away from it, not add to it.
usage: mirror.py make NAME | show NAME ...      then nft_big.py ask NAME-mirror"""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

O, W = Path(os.environ['LEGO_ROOT']) / 'outputs', Path(__file__).parent


def make(name):
    start = torch.load(O / 'grpo-2/weights-10/model.pt', map_location='cpu', weights_only=True, mmap=True)
    there = torch.load(O / f'grpo-2-keep/{name}.pt', map_location='cpu', weights_only=True)
    torch.save({k: 2 * start[k].float() - v.float() for k, v in there.items()}, O / f'grpo-2-keep/{name}-mirror.pt')
    print('made', name, 'moved', round(float(sum((v.float() - start[k].float()).square().sum() for k, v in there.items())) ** .5, 4))


def gaps(start, other, value):
    of = {}
    for a, c in zip(start['rows'], other['rows'], strict=True):
        assert a['key'] == c['key']
        of.setdefault(tuple(a['key'][:2]), {True: [], False: []})[a['success']].append(value(a, c))
    return np.array([np.mean(o[True]) - np.mean(o[False]) for o in of.values() if o[True] and o[False]])


def show(*names):
    read, rng = lambda n: json.loads((W / f'nft-big-{n}.json').read_text()), np.random.default_rng(0)
    for name in names:
        start, there, back = read('start'), read(name), read(f'{name}-mirror')
        for what, value in (('flow loss fell', lambda a, c: a['loss'] - c['loss']), ('log-probability rose', lambda a, c: c['prob'] - a['prob'])):
            x, y = gaps(start, there, value), gaps(start, back, value)
            for part, v in (('there', x), ('back', y), ('LEARNED', (x - y) / 2), ('side effect', (x + y) / 2)):
                low, high = np.percentile([rng.choice(v, len(v)).mean() for _ in range(4000)], (2.5, 97.5))
                print(f'{name}, {what}, {part}: {v.mean():+.4f} ({low:+.4f} to {high:+.4f}), above 0 in {(v > 0).sum()} of {len(v)}')
    print('MIRROR DONE')


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    dict(make=make, show=show)[what](*rest)
