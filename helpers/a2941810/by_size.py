"""Outcomes of own attempts (training piles, never a score) by command, size of the pile and furthest stage. usage: by_size.py dagger-7 [dagger-8 ...]"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
STAGES = ('never touched the piece', 'touched the piece', 'lifted the piece', 'succeeded')
for name in sys.argv[1:]:
    rows = [json.loads(line) for line in open(P / name / 'attempts/attempts.jsonl')]
    print(f'== {name}: {len(rows)} attempts, {rows[0]["weights"]["name"].split("/")[0]}')
    size = lambda r: '80+' if r['pieces'] >= 80 else '40-79' if r['pieces'] >= 40 else 'under 40'
    for command in ('grasp', 'place', 'push'):
        for big in ('under 40', '40-79', '80+'):
            own = [r for r in rows if r['command'] == command and size(r) == big and r['test_kind'] == 'whole']
            for label, some in (('', own), ('   of these the new starts', [r for r in own if r['start'].startswith('r8n')])):
                if some:
                    stage = Counter(r['outcome'].get('furthest') for r in some)
                    touched = [r['outcome']['progress']['touched_target_ticks'] * .002 for r in some if not r['success']]
                    print(f'{command:6}{big:9}{label:28} {sum(r["success"] for r in some):3} of {len(some):3} = {np.mean([r["success"] for r in some]):4.0%} |', ', '.join(f'{s}: {stage.pop(s, 0)}' for s in STAGES), dict(stage) or '', f'| failed: middle time in touch {np.median(touched):.1f} s, decisions {np.median([r["decisions"] for r in some if not r["success"]]):.0f}' if touched else '')
