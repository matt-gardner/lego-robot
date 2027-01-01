"""Chooses once the ~30 distance sets that are never taught (coordinator, Jan 1 04:20Z): whole piles, two thirds with a ruler (two clear studs or tubes at every distance). Writes held-sets.json, read by loop_fresh.py. usage: hold_sets.py"""
import collections
import json
import os
from pathlib import Path

import numpy as np

import loop_publish

W, P = Path(__file__).parent, Path(os.environ['LEGO_PLANNER'])
assert not (W / 'held-sets.json').exists(), 'chosen already'
rulers = {r['trajectory']: r for r in map(json.loads, (P / 'work/sight-sets/rulers.jsonl').read_text().splitlines())}
never, of, every = loop_publish.barred(), collections.defaultdict(list), [json.loads(line) for line in (P / 'loop/answered.jsonl').read_text().splitlines()]
for r in every:
    if r.get('line') and r['trajectory'].split('/')[0] not in never:
        of[r['line']].append(dict(r, ruler=r['ruler'] if 'ruler' in r else (rulers[r['trajectory']].get('ruler') if rulers[r['trajectory']].get('ruler') is not None else max(rulers[r['trajectory']].get('studs_clear') or 0, rulers[r['trajectory']].get('tubes_clear') or 0) >= 2)))
of = {k: v for k, v in of.items() if len(v) >= 4}
others = collections.Counter(r['trajectory'].split('/')[0] for r in every if not r.get('line'))
pile = lambda line: of[line][0]['trajectory'].split('/')[0]
rng, chosen, piles = np.random.default_rng(11), [], set()
for ruler, many in ((True, 20), (False, 10)):
    own = [k for k in sorted(of) if all(r['ruler'] for r in of[k]) == ruler]
    own = sorted(rng.permutation(own), key=lambda k: others[pile(k)] > 4)  # Rather piles that have taught little else.
    for k in own:
        if sum(c[1] == ruler for c in chosen) == many:
            break
        if pile(k) not in piles:
            chosen.append((str(k), ruler)), piles.add(pile(k))
(W / 'held-sets.json').write_text(json.dumps(dict(piles=sorted(piles), lines={k: of[k] for k, _ in chosen}), indent=0))
print(len(of), 'sets with 4 or more;', len(chosen), 'held back,', sum(r for _, r in chosen), 'with a ruler,', sum(len(of[k]) for k, _ in chosen), 'answers; other answers on these piles, no longer drawn:', sum(others[p] for p in piles))
