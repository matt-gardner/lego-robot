"""Starts for comparing two sets of weights on all small validation piles, from the evaluation corrections: per command and pile one from rest and two near the pieces.

usage: wide_starts.py OUT.json
Near starts of one pile are two targets of the same state where there are any, so that they also show whether the policy goes where it is told.
A correction holds the recording it left, from the first tick, so its own target can also be asked for from rest.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

W = Path(__file__).parent
FOLDER = '../corrections/round-1-evaluation-starts/trajectories/'
WHOLE = dict(phase='approach', offset_s=0.)  # As the whole starts of the RL run.
rng = np.random.default_rng(20261224)
piles, out = defaultdict(list), []
for row in json.loads((W / 'evaluation_rows.json').read_text()):
    if row['pieces'] < 40:
        piles[row['command'], row['pile']].append(row)
for command in ('grasp', 'place', 'push', 'view'):
    for pile in sorted(p for c, p in piles if c == command):
        own = [piles[command, pile][i] for i in rng.permutation(len(piles[command, pile]))]
        near = [r for r in own if r['tick'] * .002 > 1]
        states = defaultdict(dict)
        for r in near:
            states[r['state'], r['decision']].setdefault((r['target'], str(r['goal'])), r)
        pairs = [list(s.values())[:2] for s in states.values() if len(s) > 1]
        chosen = pairs[int(rng.integers(len(pairs)))] if pairs else near[:2]
        seen = {(r['target'], str(r['goal'])) for r in chosen}
        rest = next((r for r in own if (r['target'], str(r['goal'])) not in seen), own[0])
        for kind, r, late in [('from rest', rest, WHOLE), *[('near', r, r['late']) for r in chosen]]:
            number = len(out)
            out.append(dict(name=f'{pile}-{command}-{number:03}', number=number, seed=0, kind=f'{command} {kind}', command=command, pile=pile, trajectory=FOLDER + r['trajectory'],
                            late=late, target=r['target'], goal=r['goal'], state=r['state'] if kind == 'near' else None, decision=r['decision'], moment=r['moment'], pieces=r['pieces'], left_s=r['left_s'], pair=bool(pairs) and kind == 'near'))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(len(out), 'starts,', len({r['pile'] for r in out}), 'piles')
for kind in dict.fromkeys(r['kind'] for r in out):
    own = [r for r in out if r['kind'] == kind]
    print(f"{kind:16} {len(own):3} on {len({r['pile'] for r in own})} piles, {sum(r['pair'] for r in own)} in pairs of one state", dict(Counter(r['moment'] for r in own)) if 'near' in kind else '')
