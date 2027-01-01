"""How the failed pushes of the model's own attempts end: piece short of the goal, and is the hand gone or at the piece? Training piles only. usage: push_ends.py FOLDER ..."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

from push_panel import hand

for name in sys.argv[1:]:
    out = Path(os.environ['LEGO_PLANNER']) / 'other-commands' / name / 'attempts'
    rows = [json.loads(line) for line in (out / 'attempts.jsonl').read_text().splitlines()]
    print(name, len(rows), {k: f"{sum(bool(r['success']) for r in rows if r['command'] == k)}/{n}" for k, n in Counter(r['command'] for r in rows).items()},
          'states kept', len(list((out / 'states').glob('*'))) if (out / 'states').exists() else 0, 'on tasks', len({r['start'] for r in rows if (out / 'states' / f"{r['attempt']}.states").exists()}))
    for command in ('push', 'place'):
        print('  ', command, 'failed:', Counter((str(r['outcome'].get('failure')), str(r['outcome'].get('furthest'))) for r in rows if r['command'] == command and not r['success']).most_common(8))
    row = next(r for r in rows if r['command'] == 'push')
    with np.load(out / 'motion' / f"{row['attempt']}.npz", allow_pickle=True) as m:
        print('   motion holds', {k: m[k].shape for k in m.files})
    print('   measured, first failed push', next((r['outcome'] for r in rows if r['command'] == 'push' and not r['success']), None))
