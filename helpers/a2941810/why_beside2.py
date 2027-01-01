"""After why_beside.py (looked at afterwards, so a hint only): is the depth answer's shortness a share of the depth; and is the sideways error a choice of another grip (the four plans agree or scatter, moving along the piece) or a miss. usage: why_beside2.py WEIGHTS"""
import json
import sys

import numpy as np

from why_beside import W, split

rows = [r for r in json.loads((W / f"why-beside-{sys.argv[1].replace('/', '-')}.json").read_text()) if r['row'] < 48 and r['true_depth'] > 0]
for g in ('untaught', 'taught'):
    own = [r for r in rows if r['group'] == g]
    depth = np.array([r['true_depth'] for r in own])
    ratio = np.array([np.mean([p['depth'] for p in r['plans']]) for r in own]) / depth
    way = np.array([r['way'] for r in own])
    for low, high in ((0, 60), (60, 90), (90, 120), (120, 160), (160, 400)):
        k = (depth >= low) & (depth < high)
        if k.sum():
            print(g, f'true depth {low}-{high} mm: {k.sum()} states, answer/true median {np.median(ratio[k]):.3f}, quarter to three quarters {np.percentile(ratio[k], 25):.3f} {np.percentile(ratio[k], 75):.3f}, way median {np.median(way[k]):.0f}')
    for r in own:
        r['e'] = [np.array(split(r, p)[0]) for p in r['plans'] if p['closes'] < 50]
        r['t'] = [p['turn'] for p in r['plans'] if p['closes'] < 50]
    k = [r for r in own if 15 <= r['way'] < 120 and r['e']]
    best, mean = [min(np.linalg.norm(e) for e in r['e']) for r in k], [np.linalg.norm(np.mean(r['e'], 0)) for r in k]
    print(g, f'15-120 mm: error of the best of four plans {np.median(best):.1f}, of their mean {np.median(mean):.1f}; turn off median {np.median([np.mean(r["t"]) for r in k]):.0f} deg')
    for low, high in ((0, 10), (10, 20), (20, 181)):
        j = [r for r in k if low <= np.mean(r['t']) < high]
        if j:
            print('   ', f'turn off {low}-{high} deg: {len(j)} states, along {np.median([abs(np.mean(r["e"], 0)[0]) for r in j]):.1f}, across {np.median([np.hypot(*np.mean(r["e"], 0)[1:]) for r in j]):.1f}')
    sets = {}
    for r in k:
        sets.setdefault(r['set'], []).append(np.mean(r['e'], 0))
    many = [np.array(x) for x in sets.values() if len(x) >= 3]
    print(g, f'sets with 3+ distances: {len(many)}; share of sets whose sideways error has one sign at every distance {np.mean([abs(np.sign(x[:, 1]).sum()) == len(x) for x in many]):.0%}')
