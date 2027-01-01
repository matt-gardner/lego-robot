"""Does the at-the-piece part of pairs.py and draws.py work? Pairs made up from the set itself: half of rl46's two-goal states called near. Nothing is saved over pairs.json. usage: near_try.py rl46"""
import json, os, sys
from pathlib import Path
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import pairs, draws
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
found = pairs.read(f'round-{sys.argv[1]}')
s = Snapshot(Path(os.environ['LEGO_ROOT']) / f'data/corrections/round-{sys.argv[1]}/sft')
for n in (0, 20, 60):
    names = sorted(found)
    pairs.read = lambda _: {('near:' if i < n else '') + k: found[k] for i, k in enumerate(names)}
    w = CorrectionWindows(s, 2, .5, 2, None, 0, .8, None, None)
    d = draws.Draw(w.draw, s, 2, .75)
    for _ in range(84):
        assert len(d(32)) == 32
    print(n, {k: v for k, v in d.tally.items() if 'pair' in k}, 'most turns of a near one', max([v for k, v in d.paired.items() if k.startswith('near:')], default=0))
