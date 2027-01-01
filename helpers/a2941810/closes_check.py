"""Where do the jaws close in the drawn windows of a staged run's turned scenes? usage: closes_check.py RUN [STEPS]      Files only, no pictures."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionBatches, CorrectionWindows

words, found = json.loads((ROOT / 'outputs' / sys.argv[1] / 'prepared.json').read_text())['argv'], {}
for flag, value in zip(words, words[1:]):
    if flag.startswith('--'):
        found[flag] = value
one = lambda flag, kind=str: kind(found[flag])
snapshot = Snapshot(Path(one('--corrections')))
windows = CorrectionWindows(snapshot, one('--seed', int), one('--corrections-at-decision', float), one('--corrections-groups', int), one('--corrections-closing', float), one('--corrections-turned', int), one('--corrections-newest', float), None, one('--corrections-instead', json.loads))
size, more = one('--corrections-batch', int), windows.more
batches = SimpleNamespace(snapshot=snapshot)
print('scenes', more, '| windows a step', size)
steps, sizes = defaultdict(list), Counter()
for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 60):
    keys = windows.draw(size)[size - more['count'] * more['lies']:]
    sizes[len({windows.state_of.get(key) for key in keys})] += 1
    for key in keys:
        steps['stay' if snapshot.view.report['corrections'][windows.recording[key]]['stay'] else 'turn'].append(CorrectionBatches.closes(batches, key))
print('states a step', dict(sizes))
for kind, values in steps.items():
    print(kind, len(values), 'windows; jaws close at step', np.percentile(values, [0, 10, 50, 90, 100]).astype(int).tolist(), '| not within the window', f'{np.mean(np.array(values) == 50):.0%}')
