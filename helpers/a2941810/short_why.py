"""Short first closings (21f1f7ff, Jan 1): is the distance misjudged, or does the hand close before the end of a right way?
At each decision before the first closing whose saved plan contains a closing: how much nearer to the fitting grasp would the hand have closed by that plan than it really closed?
  ~0 mm: it had meant that short place all along (distance misjudged). About the whole shortfall: the earlier plan was right and it closed early.
CPU only. usage: short_why.py"""
import json
from pathlib import Path

import numpy as np

import byheart as b

rows = [json.loads(line) for line in (b.P / 'results/first-closing-axes.jsonl').read_text().splitlines()]
out, left = [], 0
for x in [x for x in rows if "off_world" in x]:
    base = b.P / 'loop/plays'
    files = [base / k / f"{x['attempt']}.npz" for k in ('motion', 'decisions')]
    off = np.asarray(x['off_world'], float)
    if not all(f.exists() for f in files) or x['ray'] is None:
        left += 1
        continue
    m, d = map(np.load, files)
    tick, times, plans = x['tick'], d['time_s'], d['plan_rad']
    real = np.asarray(b.p.hand(m['joint_positions_rad'][min(int(np.searchsorted(m['time_s'], tick * .002)), len(m['time_s']) - 1)]))
    u, found = off / np.linalg.norm(off), []
    for at, plan in zip(times, plans):
        if at >= tick * .002:
            break
        row = int(b.closes(plan))
        if row < 50:
            way = np.asarray(b.p.hand(plan[row])) - real
            found.append([tick * .002 - at, row / 30, 1e3 * float(way @ u), 1e3 * float(np.linalg.norm(way))])
    along = abs(x['ray']) > .71 * np.linalg.norm(off)
    kind = 'holds' if x['success'] and np.linalg.norm(off) < 10 or x['group'] == 'holds' else 'small miss' if np.linalg.norm(off) <= 10 else ('short' if x['ray'] > 0 else 'far') if along else 'otherwise'
    out.append(dict(kind=kind, size=float(np.linalg.norm(off)), ray=x['ray'], group=x['group'], found=found))
print(len(rows), 'rows, without files', left, {k: sum(o['kind'] == k for o in out) for k in {o['kind'] for o in out}}, 'groups', {g: sum(x['group'] == g for x in rows) for g in {x['group'] for x in rows}})
print('mean ray by kind', {k: round(float(np.mean([o['ray'] for o in out if o['kind'] == k])), 1) for k in {o['kind'] for o in out}})
for kind in ('short', 'far', 'otherwise', 'small miss', 'holds'):
    own = [o for o in out if o['kind'] == kind]
    for name, low, high in (('last plan before', 0, .55), ('0.55-1.1 s before', .55, 1.1), ('1.1-1.7 s before', 1.1, 1.7)):
        some = [(o, f) for o in own if (c := [f for f in o['found'] if low < f[0] <= high]) for f in c[-1:]]
        if some:
            near, miss = np.array([f[2] for _, f in some]), np.array([o['size'] for o, _ in some])
            print(f"{kind:10} {name:18} {len(some):3} of {len(own):3} plans with a closing | nearer to the grasp than it really closed: median {np.median(near):5.1f} mm (quarter {np.percentile(near, 25):5.1f} to {np.percentile(near, 75):5.1f}) | the miss itself {np.median(miss):5.1f} mm | plan would have made up over half of it: {np.mean(near > miss / 2):4.0%} | planned closing later than the real one: {np.median([f[1] - f[0] for _, f in some]):5.2f} s")
