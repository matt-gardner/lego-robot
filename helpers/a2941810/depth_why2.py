"""After depth_why.py (looked at afterwards, a hint): does the planned closing's error along the line of sight follow the depth answer the model gives BEFORE it has a plan (noise only)? usage: depth_why2.py WEIGHTS"""
import json
import pickle
import sys

import numpy as np

from why_beside import W, split

name = sys.argv[1].replace('/', '-')
said = {(r['name'], r['group']): r for r in pickle.loads((W / f'depth-why-{name}.pkl').read_bytes())}
rng = np.random.default_rng(0)
for g in ('untaught', 'taught'):
    own = [r for r in json.loads((W / f'why-beside-{name}.json').read_text()) if r['group'] == g and r['row'] < 48 and 15 <= r['way'] < 120 and (r['name'], g) in said]
    own = [r for r in own if any(p['closes'] < 50 for p in r['plans'])]
    along = np.array([np.mean([split(r, p)[0][0] for p in r['plans'] if p['closes'] < 50]) for r in own])
    for key in ('noise only', 'own plan'):
        x = np.array([1e3 * (said[r['name'], g]['said'][key] - said[r['name'], g]['true']) for r in own])
        sets = np.array([r['set'] for r in own])
        each = [np.flatnonzero(sets == s) for s in sorted(set(sets))]
        c = [np.corrcoef(x[j], along[j])[0, 1] for j in (np.concatenate([each[i] for i in rng.integers(len(each), size=len(each))]) for _ in range(1000))]
        right = abs(x) <= 4
        print(f'{g:8} {key:10} {len(own)} states: answer off median {np.median(x):+.1f} (abs {np.median(abs(x)):.1f}) | plan off along {np.median(along):+.1f} (abs {np.median(abs(along)):.1f}) | correlation {np.corrcoef(x, along)[0, 1]:.2f} ({np.percentile(c, 2.5):.2f} to {np.percentile(c, 97.5):.2f}), {np.polyfit(x, along, 1)[0]:.2f} mm per mm | plan off along, abs: answer within 4 mm {np.median(abs(along[right])):.1f} ({right.sum()}), else {np.median(abs(along[~right])):.1f}')
