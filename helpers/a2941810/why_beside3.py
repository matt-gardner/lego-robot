"""Is the depth answer short because the piece is deep, or because the hand still has far to go? And within one set, where only the distance differs: how many mm does the answer, and the planned closing, move per mm the hand stands farther off? usage: why_beside3.py WEIGHTS ..."""
import json
import sys

import numpy as np

from why_beside import W

for name in sys.argv[1:]:
    rows = [r for r in json.loads((W / f"why-beside-{name.replace('/', '-')}.json").read_text()) if r['row'] < 48 and r['true_depth'] > 0]
    for g in ('untaught', 'taught'):
        own = [r for r in rows if r['group'] == g]
        x = np.array([[1, r['way'] / 10, (r['true_depth'] - 90) / 10] for r in own])
        y = np.array([np.log(np.mean([p['depth'] for p in r['plans']]) / r['true_depth']) for r in own])
        c = np.linalg.lstsq(x, y, rcond=None)[0]
        sets = {}
        for r in own:
            if any(p['closes'] < 50 for p in r['plans']):
                sight = np.asarray(r['sight']) / np.linalg.norm(r['sight'])
                sets.setdefault(r['set'], []).append((r['true_depth'], np.mean([p['depth'] for p in r['plans']]), np.linalg.norm(r['sight']), np.linalg.norm(r['sight']) + np.mean([np.asarray(p['off']) @ sight for p in r['plans'] if p['closes'] < 50])))
        a, b = [], []
        for s in map(np.array, sets.values()):
            if len(s) >= 3 and np.ptp(s[:, 0]) > 15:
                a.append(np.polyfit(s[:, 0], s[:, 1], 1)[0])
                b.append(np.polyfit(s[:, 2], s[:, 3], 1)[0])
        print(name, g, f'answer short, % per 10 mm still to go {100 * c[1]:+.1f}, per 10 mm deeper {100 * c[2]:+.1f} | within {len(a)} sets: depth answer follows {np.median(a):.2f} mm per mm ({np.percentile(a, 25):.2f} to {np.percentile(a, 75):.2f}), planned closing {np.median(b):.2f} ({np.percentile(b, 25):.2f} to {np.percentile(b, 75):.2f})')
