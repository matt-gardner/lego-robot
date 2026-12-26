"""Starts from rest whose NUMBERS really are alike: do they get different grasps? usage: audit_start_twins.py AUDIT_DIR

The policy is told direction and apparent size of the piece as nine numbers, among them how it lies. From rest a small piece spans about .05, so the usual tolerance of .05 hides the lie. Here size counts relative to itself:
direction within 3 degrees, size within 20%, and the shape numbers (sight 3, 4, 7, 8 and 6 over the size) within SHAPE. Compared are the final grasps: angle between the ways the jaws close, 0 to 90 degrees.
Near 0 agreement; near 90 the other pair of faces, a choice between two good grasps; between, a difference that the lie should decide. Chance for angles without any relation: 22% under 20, 56% from 20 to 70, 22% over 70.
Second, a kernel ridge guess of the final grasp's angle on piles it has not seen, from the numbers alone.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from audit_table import wrap

rows = {}
for line in (Path(sys.argv[1]) / 'ordinary.jsonl').read_text().splitlines():
    row = json.loads(line)
    if 'error' not in row and row['folder_name'] not in rows and 'grasp_facing' in row:
        rows[row['folder_name']] = row  # The first moment.
rows = list(rows.values())
sight = np.array([row['sight'] for row in rows])
size = sight[:, 2:3]
shape = sight[:, [3, 4, 6, 7, 8]] / size
final = np.array([row['grasp_facing'] for row in rows])
home = np.array([row['history'][3] for row in rows])
print(len(rows), 'starts; joints spread, deg', np.degrees(home.std(0)).round(2).tolist(), '; apparent size, half the sum of both widths:', np.percentile(size, [5, 50, 95]).round(3).tolist())
share = lambda v: [f'{np.mean(v < 20):.0%}', f'{np.mean((v >= 20) & (v <= 70)):.0%}', f'{np.mean(v > 70):.0%}']
long = np.linalg.norm(shape[:, :2], axis=1)
for words, tolerance in (('usual tolerance, .05', None), ('shape within .3', .3), ('shape within .2', .2), ('shape within .1', .1), ('shape within .05', .05)):
    parts = [sight[:, [0, 1, 5]] / np.radians(3)] + ([sight[:, [2, 3, 4, 6, 7, 8]] / .05] if tolerance is None else [np.log(size) / np.log(1.2), shape / tolerance])
    pairs = cKDTree(np.hstack(parts)).query_pairs(1., p=np.inf, output_type='ndarray')
    for name, mask in (('all', np.ones(len(rows), bool)), ('clearly longer than wide', long > .3)):
        some = pairs[mask[pairs].all(1)] if len(pairs) else pairs
        if len(some) >= 20:
            apart = np.abs(wrap(final[some[:, 0]] - final[some[:, 1]]))
            print(f'{words:<22} {name:<26} {len(some):>6} pairs, {len(np.unique(some)):>5} starts; final grasps under 20 / 20-70 / over 70 deg apart: {" ".join(share(apart))}')
piles = np.array([row['pile'] for row in rows])
names = np.random.default_rng(0).permutation(np.unique(piles))
part = np.array([{name: i % 5 for i, name in enumerate(names)}[p] for p in piles])
wanted = np.c_[np.sin(np.radians(2 * final)), np.cos(np.radians(2 * final))]
for words, x in (('direction only', sight[:, [0, 1, 5]]), ('direction and size', np.c_[sight[:, [0, 1, 5]], np.log(size)]), ('direction, size and shape', np.c_[sight[:, [0, 1, 5]], np.log(size), shape])):
    best = None
    for width in (.5, 1., 2.):
        said = np.empty_like(wanted)
        for k in range(5):
            inside = part != k
            z = (x - x[inside].mean(0)) / x[inside].std(0)
            d = lambda p, q: np.maximum((p ** 2).sum(1)[:, None] + (q ** 2).sum(1) - 2 * p @ q.T, 0) / x.shape[1]
            fit = np.linalg.solve(np.exp(-d(z[inside], z[inside]) / width) + .1 * np.eye(inside.sum()), wanted[inside])
            said[~inside] = np.exp(-d(z[~inside], z[inside]) / width) @ fit
        off = np.abs(wrap(np.degrees(np.arctan2(said[:, 0], said[:, 1])) / 2 - final))
        best = off if best is None or np.median(off) < np.median(best) else best
    print(f'guess of the final grasp from {words:<26}: off by {np.percentile(best, [25, 50, 75]).round(0).tolist()} deg, under 20 / 20-70 / over 70: {" ".join(share(best))}; pieces clearly longer than wide {" ".join(share(best[long > .3]))} ({(long > .3).sum()})')
