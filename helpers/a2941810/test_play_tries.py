"""Which weights a try gets, on a copy of the list. CPU."""
import json
from pathlib import Path
import tempfile

import play_worker as p

p.Tries.FILE = Path(tempfile.mkdtemp(dir='/tmp')) / 'tries.json'
old, new = 'night-1/weights-900-mean', p.newest()
p.Tries.FILE.write_text(json.dumps({'look-3': old, '20261230-073100-7b06': old}))
ask = lambda name, seed, first, model='rl': p.Tries().weights(dict(episode=name, seed=seed, first=first, model=model))
assert ask('20261230-073100-7b06', 5, False) == old  # Open before the change: keeps its own.
assert ask('20261230-073100-7b06', 5, True) == old  # Sent again after the worker began anew.
assert ask('look-3', 7, True) == new != old  # A name used a second time.
assert ask('look-3', 7, False) == new
assert ask('look-4', 1, True, 'best') == p.BEST
p.Tries.FILE.write_text(json.dumps({'try-a': dict(weights=old, seed=1)}))
assert ask('try-a', 1, True) == old and ask('try-a', 2, True) == new
print('all right; newest', new)
