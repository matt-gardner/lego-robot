#!/bin/bash
# WHY (coordinator, Dec 31 19:2xZ), right after the standard test: does what C-1 was taught carry over to piles no lesson used?
# usage: why_c1.sh WEIGHTS-MEAN     Before (3280 mean) and after on the same states: fresh-stand-1/-2 never taught, stand-mass-7/-8 taught in set 52. ~10 min of GPU. Then, only if asked: why_c1.sh WEIGHTS-MEAN probe
cd "$(dirname "$0")"; . ./env.sh; export LEGO_ROOT LEGO_PLANNER CODES PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."; quiet() { grep -v -e objc -e jitc -e WARN -e Reduc -e "Loading w"; }
F="$LEGO_PLANNER/other-commands/fresh-stand-2/before-lift/trajectories"
[ -d "$F" ] && [ ! -s mine-mine-fresh-stand-2.pkl ] && "$PY" -W ignore byheart.py prepare mine "$F" 2>&1 | quiet | tail -1
P=$(ls mine-mine-fresh-stand-[12].pkl mine-mine-stand-mass-[78].pkl)
if [ "$2" != probe ]; then
  for w in night-3/weights-3280-mean "$1"; do say "$w"; "$PY" -W ignore mine.py "$w" $P 2>&1 | quiet | cut -c1-260; mkdir -p "why/$(echo "$w" | tr / -)"; for f in $P; do mv "mined-${f%.pkl}.json" "why/$(echo "$w" | tr / -)/"; done; done
  "$PY" - "why/$(echo "$1" | tr / -)" <<'E'
import json, sys
from pathlib import Path
import numpy as np
before, after = Path('why/night-3-weights-3280-mean'), Path(sys.argv[1])
read = lambda d, names: {k: v for n in names for f in d.glob(f'mined-mine-mine-{n}.json') for k, v in json.loads(f.read_text()).items()}
for group, names in (('NEVER TAUGHT', ('fresh-stand-1', 'fresh-stand-2')), ('TAUGHT in set 52', ('stand-mass-7', 'stand-mass-8'))):
    a, b = read(before, names), read(after, names)
    keys, rng = sorted(a.keys() & b.keys()), np.random.default_rng(0)
    piles = sorted({k.split('/')[0] for k in keys})
    of = {p: [k for k in keys if k.startswith(p + '/')] for p in piles}
    draws = [[k for p in rng.choice(piles, len(piles)) for k in of[p]] for _ in range(1000)]
    print(f'{group}: {len(keys)} states, {len(piles)} piles')
    for name, value in (('wrong plans, share', lambda d, ks: 100 * np.mean([d[k]['wrong'] for k in ks])), ('turn wrong, share', lambda d, ks: 100 * np.mean([d[k]['turn_wrong'] for k in ks])), ('wrong in 3 of 4', lambda d, ks: 100 * np.mean([d[k]['wrong'] >= .75 for k in ks])),
                        ('off, mm, median', lambda d, ks: np.median([d[k]['off_mm'] for k in ks])), ('off, degrees, median', lambda d, ks: np.median([d[k]['off_deg'] for k in ks]))):
        change = [value(b, ks) - value(a, ks) for ks in draws]
        print(f'   {name:22} before {value(a, keys):5.1f} after {value(b, keys):5.1f} change {value(b, keys) - value(a, keys):+5.1f} (95% over piles {np.percentile(change, 2.5):+.1f} to {np.percentile(change, 97.5):+.1f})')
    for low, high in ((0, 10), (10, 30), (30, 60), (60, 181)):  # The two groups do not need the same turns (21f1f7ff).
        some = [k for k in keys if low <= a[k]['need_deg'] < high]
        if some:
            print(f'   needs {low}-{high} deg: {len(some):4} states, wrong plans before {100 * np.mean([a[k]["wrong"] for k in some]):5.1f} after {100 * np.mean([b[k]["wrong"] for k in some]):5.1f}')
E
else
  "$PY" -W ignore probe_where.py features "$1" $(ls mine-mine-stand-mass-1b.pkl mine-mine-stand-mass-[2-8].pkl mine-mine-fresh-stand-[12].pkl) 2>&1 | quiet; "$PY" -W ignore probe_where.py fit "$1" 20 2>&1 | quiet
fi
say "WHY OVER"
