"""How often each recording of a run's correction sets was drawn in its own 450 steps. usage: draws_table.py RUN ...      files only"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

for run in sys.argv[1:]:
    argv = json.loads((ROOT / 'outputs' / run / 'prepared.json').read_text())['argv']
    last = lambda flag, kind=str, other=None: kind(argv[len(argv) - argv[::-1].index(flag)]) if flag in argv else other
    snap = Snapshot(Path(last('--corrections')))
    windows = CorrectionWindows(snap, last('--seed', int), last('--corrections-at-decision', float), last('--corrections-groups', int), last('--corrections-closing', float), last('--corrections-turned', int), last('--corrections-newest', float), last('--corrections-reserved'), last('--corrections-instead', json.loads))
    entries, rows, times, same = snap.view.report['corrections'], snap.view.report['recordings'], Counter(), Counter()
    for _ in range(450):
        for key in windows.draw(16):
            times[snap.segments[snap.data[key][2]][0]['recording_id']] += 1
            same[key] += 1
    groups = defaultdict(list)
    for rid, entry in entries.items():
        groups[entry.get('newest') or 'older', rows[rid]['command']].append(times[rid])
    print(run, '| windows drawn', sum(same.values()), 'of them different', len(same), '| most often one window', max(same.values()))
    for (name, command), n in sorted(groups.items()):
        n = np.array(n)
        print(f'  {name:32} {command:6} {len(n):5} recordings | draws each {n.mean():5.2f}, of those that came up {n[n > 0].mean() if n.any() else 0:5.2f} | never {np.mean(n == 0) * 100:3.0f}% | 95% up to {np.percentile(n, 95):.0f}, most {n.max()}')
