"""The answers of depth_first.py at equal camera distance, and only where the piece shows (21f1f7ff: distance and shortness are tied). CPU. usage: depth_table.py WEIGHTS"""
import json
from pathlib import Path
import sys

import numpy as np

W = Path(__file__).parent
rows = [json.loads(line) for line in (W / f"depth-first-{sys.argv[1].replace('/', '-')}.jsonl").read_text().splitlines()]
rng = np.random.default_rng(0)
print(sys.argv[1], len(rows), 'decisions |', {k: sum(r['kind'] == k for r in rows) for k in ('short', 'far', 'otherwise', 'small miss', 'holds')})


def line(title, own, error):
    if len(own) < 4:
        return print(f'  {title:34} {len(own):3}: too few')
    e = np.array([error(r) for r in own])
    m = [np.median(rng.choice(e, len(e))) for _ in range(1000)]
    print(f"  {title:34} {len(own):3} | error median {np.median(e):6.1f} mm (95% {np.percentile(m, 2.5):6.1f} to {np.percentile(m, 97.5):6.1f}), quarters {np.percentile(e, 25):6.1f} to {np.percentile(e, 75):6.1f} | ray miss {np.median([r['ray'] for r in own]):5.1f}")


now = lambda r: float(np.mean(r['said'][:3])) - r['true_now']
then = lambda r: float(np.mean(r['said'][max(0, r['row'] - 2):r['row'] + 3])) - r['true_closing']
for what, error, true, fits in (('NOW: said (mean of the first 3 rows) minus true', now, 'true_now', lambda r: (r['pixels'] or 0) > 200), ('AT THE PLANNED CLOSING: said (mean of 5 rows) minus true at the real closing', then, 'true_closing', lambda r: r['row'] < 50 and (r['pixels'] or 0) > 200)):
    for back in (0, 1):
        some = [r for r in rows if r['back'] == back and r[true] > 0 and fits(r)]
        print(f"{what}; {'last decision' if back == 0 else 'the one before'}; piece in view ({len(some)})")
        for low, high in ((0, 70), (70, 90), (90, 120), (120, 400)):
            for kind in ('short', 'holds'):
                line(f'{low}-{high} mm away, {kind}', [r for r in some if low <= r[true] < high and r['kind'] == kind], error)
        for kind in ('short', 'otherwise', 'small miss', 'holds'):
            line(f'all, {kind}', [r for r in some if r['kind'] == kind], error)
        x, y, t = (np.array([f(r) for r in some]) for f in (error, lambda r: r['ray'], lambda r: r[true]))
        rest = lambda v: v - np.polyval(np.polyfit(t, v, 2), t)
        if len(some) > 10:
            print(f'  error and ray miss, correlation {np.corrcoef(x, y)[0, 1]:5.2f}; at equal distance {np.corrcoef(rest(x), rest(y))[0, 1]:5.2f}')
