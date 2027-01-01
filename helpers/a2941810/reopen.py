"""How wide are the jaws before each closing at the piece: the first one, and those after an empty one? And what do the planner's lessons show? usage: reopen.py FOLDER ..."""
import json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from shut_errors import planner
P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
q3 = lambda x: np.percentile(x, [10, 25, 50, 75, 90]).round(1).tolist() if len(x) else None
for f in sys.argv[1:]:
    S = json.loads(Path(f'standard-{f}.json').read_text())
    first, later, most, held_wide, never, needs = [], [], [], [], [], []
    ways = defaultdict(list)
    for s in S:
        m, d = (np.load(P / f / 'attempts' / k / f"{s['attempt']}.npz") for k in ('motion', 'decisions'))
        t, jaw = np.asarray(m['time_s'], float) - float(d['time_s'][0]), np.degrees(np.asarray(m['joint_positions_rad'], float)[:, 5])
        at = [int(np.searchsorted(t, x['at'])) for x in s['shuts']]
        if not at:
            continue
        first.append(jaw[at[0]])
        later += [jaw[i] for i in at[1:]]
        begin = at[0] + 15
        stop = int(np.searchsorted(t, s['first_hold_s'])) if s['first_hold_s'] is not None else len(jaw)
        wide = jaw[begin:max(stop, begin + 1)].max() if begin < len(jaw) else np.nan
        (held_wide if s['first_hold_s'] is not None and s['first_hold_s'] > s['shuts'][0]['at'] else never).append(wide)
    print(f, 'jaws before the first empty closing, deg', q3(first), '| before later ones', q3(later), '| widest between the first empty closing and the hold', q3(held_wide), len(held_wide), '| widest after it where it never held', q3([x for x in never if np.isfinite(x)]), len(never), '| of these never over 12 deg again', int(np.sum(np.array(never) < 12)))
