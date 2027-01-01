"""Change of RIGHT and near between two learning checks, 95% range over sets. usage: learn_change.py A B [C D ...]"""
import json, sys
import numpy as np
rng = np.random.default_rng(0)
for a, b in zip(sys.argv[1::2], sys.argv[2::2]):
    A, B = (json.load(open(f'learn-{n}.json')) for n in (a, b))
    for t, (d, turn) in dict(RIGHT=(6, 12), near=(10, 20)).items():
        f = lambda r: np.mean([np.hypot(p[1], p[2]) <= d and p[3] <= turn and p[0] < 50 for p in r['plans']])
        for g in ('taught', 'untaught'):
            k = [i for i, r in enumerate(A) if r['group'] == g and r['row'] < 48]
            x, y, s = (np.array(v) for v in ([f(A[i]) for i in k], [f(B[i]) for i in k], [A[i]['set'] for i in k]))
            e = [np.flatnonzero(s == q) for q in sorted(set(s))]
            m = [(y - x)[np.concatenate([e[i] for i in rng.integers(len(e), size=len(e))])].mean() for _ in range(2000)]
            print(a, '->', b, t, g, f'{x.mean():.1%} -> {y.mean():.1%} ({(y - x).mean():+.1%}, {np.percentile(m, 2.5):+.1%} to {np.percentile(m, 97.5):+.1%})')
