"""The 40 fixed tasks that measure the RL test (rl-plan.md): grasps on training piles, 28 from rest and 12 late, from the practice play. -> other-commands/rl-measure-1/STARTS.json (4 tries each, fixed seeds) and TASKS.txt
Drawn blind to how a try failed: of each kind as many that succeeded once as failed once, as far as there are, so that few are always or never solved. A pile only once; RL plays none of these piles."""
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
starts = {r['name']: r for r in json.loads((P / 'practice-1/STARTS.json').read_text())}
tried = {}
for line in (P / 'practice-1/attempts/attempts.jsonl').read_text().splitlines():
    r = json.loads(line)
    if r['command'] == 'grasp':
        tried[r['start']] = bool(r['success'])
rng, chosen, piles = np.random.default_rng(40), [], set()
size = lambda r: '80+' if r['pieces'] >= 80 else '40-79' if r['pieces'] >= 40 else '<40'
for kind, group, won, count in (('whole', '80+', True, 6), ('whole', '80+', False, 6), ('whole', '40-79', True, 7), ('whole', '40-79', False, 7), ('whole', '<40', True, 1), ('whole', '<40', False, 1), ('late', '80+', True, 3), ('late', '80+', False, 3), ('late', '40-79', True, 3), ('late', '40-79', False, 3)):
    pool = sorted(name for name, ok in tried.items() if ok == won and starts[name]['kind'] == kind and size(starts[name]) == group)
    own = []
    for name in rng.permutation(pool):
        pile = starts[name]['trajectory'].split('/')[0]
        if len(own) < count and pile not in piles:
            own.append(str(name))
            piles.add(pile)
    assert len(own) == count, (kind, group, won, len(own))
    chosen += own
rows = [dict(starts[name], number=n, seed=640000 + 10 * k + n) for n in range(4) for k, name in enumerate(chosen)]  # All tasks once, then again: a play that breaks off has whole rounds.
folder = P / 'rl-measure-1'
folder.mkdir(exist_ok=True)
assert not (folder / 'STARTS.json').exists(), 'chosen already'
(folder / 'STARTS.json').write_text(json.dumps(rows, indent=1))
(folder / 'TASKS.txt').write_text(''.join(f"{name}\t{starts[name]['trajectory']}\n" for name in chosen))
print(len(chosen), 'tasks on', len(piles), 'piles', dict(Counter((starts[n]['kind'], size(starts[n])) for n in chosen)), '| succeeded once in practice', sum(tried[n] for n in chosen), '| tries', len(rows))
