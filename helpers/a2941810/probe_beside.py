"""The model's own turns beside the small readers', on the very same states (never taught and taught). CPU. usage: probe_beside.py WEIGHTS"""
import json
from pathlib import Path
import pickle
import sys

import numpy as np

W = Path(__file__).parent
files = sorted([*W.glob('mine-mine-stand-mass-1b.pkl'), *W.glob('mine-mine-stand-mass-[2-8].pkl'), *W.glob('mine-mine-fresh-stand-[12].pkl')])  # As `ls` gave them to the probe.
ids, sets = [], []
for f in files:
    rows = pickle.loads(f.read_bytes())
    ids += [r['id'] for r in rows]
    sets += [f.stem.removeprefix('mine-mine-')] * len(rows)
own = {}
for f in (W / 'why' / sys.argv[1].replace('/', '-')).glob('mined-*.json'):
    own.update(json.loads(f.read_text()))
sets = np.array(sets)
read = {k: np.load(W / f'probe-where/read/{k}-1.00.npz') for k in ('nothing', 'encoder', 'masklie', 'maskpoints', 'maskpatches', 'outline', 'outline+far', 'true') if (W / f'probe-where/read/{k}-1.00.npz').exists()}
assert all(i.split('/')[0] == p for i, p in zip(ids, read['true']['pile'], strict=True)), 'another order'
assert all(len(v['deg']) == len(ids) for v in read.values())
rng = np.random.default_rng(0)
for name, which in (('NEVER TAUGHT (fresh-stand-1, -2)', ('fresh-stand-1', 'fresh-stand-2')), ('TAUGHT (stand-mass-7, -8)', ('stand-mass-7', 'stand-mass-8'))):
    at = np.array([i for i, s in enumerate(sets) if s in which and ids[i] in own])
    piles = np.array([ids[i].split('/')[0] for i in at])
    model = np.array([1 - own[ids[i]]['turn_wrong'] for i in at])
    of = {p: np.flatnonzero(piles == p) for p in set(piles)}
    draws = [np.concatenate([of[p] for p in rng.choice(sorted(of), len(of))]) for _ in range(1000)]
    print(f'{name}: {len(at)} states. The model itself: turn right {model.mean():.0%}')
    for key, v in read.items():
        right = (v['deg'][at] < 12).astype(float)
        change = [(right[d] - model[d]).mean() for d in draws]
        print(f'   {key:12} {right.mean():.0%}, against the model {100 * (right - model).mean():+.0f} points ({100 * np.percentile(change, 2.5):+.0f} to {100 * np.percentile(change, 97.5):+.0f})')
