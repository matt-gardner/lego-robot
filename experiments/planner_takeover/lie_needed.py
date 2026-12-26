"""Which of the nine numbers does one need for the turn, and in what form? usage: lie_needed.py AUDIT_DIR

Guess of the final grasp's angle (180 degrees apart is the same) from the start pose of ordinary recordings, on piles not used for the fit. Kernel ridge, width and ridge chosen inside the fitting piles only.
"raw" is what the policy's first layer is given: no scaling, so distances are ruled by the direction. "each scaled" divides every number by its standard deviation among the starts. "lie over size" also divides the lie numbers by the size.
Chance: 22% under 20 degrees, middle 45.
"""
import json
from pathlib import Path
import sys

import numpy as np

from audit_table import wrap

rows = {}
for line in (Path(sys.argv[1]) / 'ordinary.jsonl').read_text().splitlines():
    row = json.loads(line)
    if 'error' not in row and row['folder_name'] not in rows and 'grasp_facing' in row:
        rows[row['folder_name']] = row
rows = list(rows.values())
s = np.array([row['sight'] for row in rows])
final = np.array([row['grasp_facing'] for row in rows])
piles = np.array([row['pile'] for row in rows])
wanted = np.c_[np.sin(np.radians(2 * final)), np.cos(np.radians(2 * final))]
names = np.random.default_rng(0).permutation(np.unique(piles))
fold = {name: i % 5 for i, name in enumerate(names)}
part = np.array([fold[p] for p in piles])
scaled = (s - s.mean(0)) / s.std(0)
ratio = s.copy()
ratio[:, [3, 4, 6, 7, 8]] /= s[:, 2:3]
ratio[:, 2] = np.log(s[:, 2])
ratio = (ratio - ratio.mean(0)) / ratio.std(0)
strong, every = [0, 1, 2, 3, 4], list(range(9))


def fit(x, inside, asked, width, ridge):
    d = lambda p, q: np.maximum((p ** 2).sum(1)[:, None] + (q ** 2).sum(1) - 2 * p @ q.T, 0)
    unit = np.median(d(x[inside][:300], x[inside][:300]))
    k = np.exp(-d(x[inside], x[inside]) / (width * unit))
    said = np.exp(-d(x[asked], x[inside]) / (width * unit)) @ np.linalg.solve(k + ridge * np.eye(len(k)), wanted[inside])
    return np.degrees(np.arctan2(said[:, 0], said[:, 1])) / 2


print(len(rows), 'starts')
for words, x in (('raw, all nine', s), ('raw, only the five with large weights', s[:, strong]), ('each scaled, all nine', scaled), ('each scaled, only those five', scaled[:, strong]), ('lie over size, all nine', ratio), ('lie over size, only those five', ratio[:, strong]), ('direction and size only', scaled[:, [0, 1, 2, 5]])):
    off = np.empty(len(rows))
    for k in range(5):
        test, inner = part == k, part == (k + 1) % 5
        learn = ~test & ~inner
        best = min(((np.median(np.abs(wrap(fit(x, learn, inner, width, ridge) - final[inner]))), width, ridge) for width in (.05, .2, 1.) for ridge in (.001, .01, .1)))
        off[test] = np.abs(wrap(fit(x, ~test, test, *best[1:]) - final[test]))
    print(f'  {words:<40} middle error {np.median(off):4.0f} deg; under 20 deg {np.mean(off < 20):4.0%}; over 45 deg {np.mean(off > 45):4.0%}', flush=True)
