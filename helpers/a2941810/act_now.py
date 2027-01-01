"""Did C-1 learn to close where it stands (21f1f7ff / coordinator, Jan 1 00:05Z)? On the stored standing hands of the carry-over check, four plans a state from the 3280 mean and from C-1: how often a plan closes without having gone to a grasp, by how much was needed. CPU, seconds.
'stays' of mine.py: the hand moves less than 4 mm and 6 degrees until it closes, and is wrong there. usage: act_now.py"""
import json
from pathlib import Path

import numpy as np

W = Path(__file__).parent
read = lambda d, names: {k: v for n in names for f in (W / 'why' / d).glob(f'mined-mine-mine-{n}.json') for k, v in json.loads(f.read_text()).items()}
rng = np.random.default_rng(0)
for group, names in (('NEVER TAUGHT', ('fresh-stand-1', 'fresh-stand-2')), ('TAUGHT', ('stand-mass-7', 'stand-mass-8')), ('ALL', ('fresh-stand-1', 'fresh-stand-2', 'stand-mass-7', 'stand-mass-8'))):
    a, b = read('night-3-weights-3280-mean', names), read('c-1-weights-492-mean', names)
    keys = sorted(a.keys() & b.keys())
    for name, low, high in (('all', 0, 999), ('little: under 8 mm and 20 deg', -1, 0), ('5-20 mm or 10-35 deg', -2, 0), ('more', -3, 0)):
        little = lambda k: a[k]['need_mm'] < 8 and a[k]['need_deg'] < 20
        middle = lambda k: not little(k) and a[k]['need_mm'] <= 20 and a[k]['need_deg'] <= 35
        own = [k for k in keys if low >= 0 or low == -1 and little(k) or low == -2 and middle(k) or low == -3 and not little(k) and not middle(k)]
        if not own:
            continue
        piles = sorted({k.split('/')[0] for k in own})
        of = {p: [k for k in own if k.startswith(p + '/')] for p in piles}
        draws = [[k for p in rng.choice(piles, len(piles)) for k in of[p]] for _ in range(1000)]
        line = f'{group}, {name}: {len(own)} states'
        for key in ('stays', 'wrong'):
            change = [np.mean([b[k][key] - a[k][key] for k in d]) for d in draws]
            line += f' | {"closes wrong where it stands" if key == "stays" else "wrong in any way"}: 3280 {np.mean([a[k][key] for k in own]):.0%}, C-1 {np.mean([b[k][key] for k in own]):.0%} ({100 * np.percentile(change, 2.5):+.0f} to {100 * np.percentile(change, 97.5):+.0f})'
        print(line)
