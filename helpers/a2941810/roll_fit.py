"""Does the planned roll fit the needed one where the hand is right to 15 degrees? usage: roll_fit.py PLANS.npz (from closing_check.py with DUMP)      No GPU."""
import json, os, sys
from pathlib import Path
import numpy as np
need = {(r['run'], r['attempt'], int(r['decision'])): r['need_from_order_deg'] for r in json.loads((Path(os.environ['LEGO_PLANNER']) / 'results/r1-compare/near-right-need.json').read_text())}
with np.load(sys.argv[1]) as z:
    keys = list(zip(z['run'].tolist(), z['attempt'].tolist(), z['decision'].tolist())); applied = z['applied']
    want = np.array([need[k[0], k[1], int(k[2])] for k in keys])
    for name in z.files:
        if name in ('run', 'attempt', 'decision', 'applied') or z[name].ndim != 3: continue
        roll = np.degrees(z[name][:, -1, 4] - applied[:, 4]); both = (abs(roll) > 2) & (abs(want) > 2)
        rng, a = np.random.default_rng(0), np.array([k[1] for k in keys]); u = sorted(set(a)); by = [np.flatnonzero(a == x) for x in u]
        f = lambda i: np.dot(roll[i], want[i]) / np.dot(want[i], want[i]); s = [f(np.concatenate([by[j] for j in rng.integers(len(by), size=len(by))])) for _ in range(2000)]
        print(f'{name:10} slope {f(np.arange(len(want))):.2f} ({np.percentile(s,2.5):.2f} to {np.percentile(s,97.5):.2f}) | planned {abs(roll).mean():.1f}, needed {abs(want).mean():.1f}, left to turn {abs(want-roll).mean():.1f} (median {np.median(abs(want-roll)):.1f}) deg | right way {(np.sign(roll)==np.sign(want))[both].sum()} of {both.sum()}')
