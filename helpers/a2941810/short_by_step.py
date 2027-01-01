"""From which step were mass grasp answers drawn in numbers, and are first closings after it less short? (21f1f7ff, Jan 1). CPU. usage: short_by_step.py"""
import json
import re

import numpy as np

import byheart as b

steps = {x['attempt']: (x['weights']['name'], x['round']) for x in map(json.loads, (b.P / 'loop/plays/attempts.jsonl').read_text().splitlines())}
rows = [x for x in map(json.loads, (b.P / 'results/first-closing-axes.jsonl').read_text().splitlines()) if 'off_world' in x and x['attempt'] in steps]
of = {}
for x in rows:
    name, _ = steps[x['attempt']]
    n = int(re.search(r'(?:step |weights-)(\d+)', name)[1]) if 'loop-1' in name or 'weights-150' in name or 'step' in name else 0
    x['name'], x['step'] = name, n
for name in sorted({x['name'].split(', mean')[0] for x in rows}):
    own = [x for x in rows if x['name'].split(', mean')[0] == name]
    print(name, len(own), 'steps', min(x['step'] for x in own), 'to', max(x['step'] for x in own), 'rounds', sorted({steps[x['attempt']][1] for x in own}))
for r in sorted({steps[x['attempt']][1] for x in rows}):
    own = [x for x in rows if steps[x['attempt']][1] == r]
    big = [x for x in own if x['error'] > 10]
    short = [x for x in big if x['ray'] > 0 and x['ray'] ** 2 > .7 * x['error'] ** 2]
    print(f"round {r}: {len(own):3} first closings, steps {min(x['step'] for x in own)}-{max(x['step'] for x in own)} | holds {sum(x['group'] == 'holds' for x in own):3} | over 10 mm {len(big):3} | short (ray over 70%) {len(short):2} = {len(short) / len(own):4.0%} | ray, median {np.median([x['ray'] for x in own]):5.1f} mm")
