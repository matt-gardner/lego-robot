"""learn_check's answers by how far the hand still has to go. usage: learn_by_way.py NAME ... (learn-NAME.json, or a path)"""
import json
from pathlib import Path
import sys
import numpy as np
way = {r['name']: r['way'] for r in json.load(open('learn-880.json'))}
good = lambda p: np.mean((np.hypot(p[:, 1], p[:, 2]) <= 6) & (p[:, 3] <= 12) & (p[:, 0] < 50))
near = lambda p: np.mean((np.hypot(p[:, 1], p[:, 2]) <= 10) & (p[:, 3] <= 20) & (p[:, 0] < 50))
base, rng = None, np.random.default_rng(0)
for n in sys.argv[1:]:
    rows = [r for r in json.load(open(n if '/' in n else f'learn-{n}.json')) if r['row'] < 48]
    base = base or rows
    for g in ('taught', 'untaught'):
        out = []
        for low, high in ((0, 200), (0, 15), (15, 30), (30, 120)):
            k = [i for i, r in enumerate(rows) if r['group'] == g and low <= way[r['name']] < high]
            p, row = np.array([x for i in k for x in rows[i]['plans']], float), np.array([rows[i]['row'] for i in k for _ in rows[i]['plans']])
            text = f'{low}-{high}: RIGHT {good(p):.0%} near {near(p):.0%} h {np.median(p[:, 1]):+.1f} b {np.median(p[:, 2]):.1f} t {np.median(p[:, 3]):.0f} row {np.median(p[:, 0] - row):+.0f}'
            if high == 200:
                gain = np.array([good(np.array(rows[i]['plans'], float)) - good(np.array(base[i]['plans'], float)) for i in k])
                sets = np.array([rows[i]['set'] for i in k])
                own = [np.flatnonzero(sets == x) for x in sorted(set(sets))]
                many = [gain[np.concatenate([own[i] for i in rng.integers(len(own), size=len(own))])].mean() for _ in range(2000)]
                text += f' (gain {gain.mean():+.1%}, {np.percentile(many, 2.5):+.1%} to {np.percentile(many, 97.5):+.1%})'
            out.append(text)
        print(Path(n).name, g, ' | '.join(out))
