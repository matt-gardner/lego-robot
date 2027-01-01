"""The mix of a DAgger step with and without the reserved endings, before the round exists: 'grasp-attempts-tonight' stands in for the newest round. Files only. usage: mix_check.py"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

W, D = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data/corrections'
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

HEAP = [f'grasp-heap-hands-20261227-{k}' for k in 'ACD']
for base, reserved, least in (('dagger-base', None, 3), ('dagger-base-endings', 'round-3-addition-place-endings', 2)):
    snap = Snapshot(D / base / 'sft')
    rule = dict(portions=[dict(sets=['grasp-attempts-tonight'], count=6, at_decision=.4), dict(sets=HEAP, count=3)], of=[], least_other=least, home=dict(file=str(W / f'blind-{base}/corrections.json'), frames=75, count=1))
    windows = CorrectionWindows(snap, 61000, .8, 2, .5, 0, .5, reserved, rule)
    entries, kinds, home = snap.view.report['corrections'], Counter(), 0
    for _ in range(450):
        batch = windows.draw(16)
        assert len(set(batch)) == 16
        for key in batch:
            name = entries[snap.segments[snap.data[key][2]][0]['recording_id']].get('newest')
            group = 'newest (stand-in)' if name == 'grasp-attempts-tonight' else 'heap' if name in HEAP else 'endings' if name and name == reserved else 'close now' if name == 'grasp-close-now-more-20261226' else 'push + view' if windows.command[key] in ('push', 'view') else f'other {windows.command[key]}'
            kinds[group] += 1
            home += key in windows.home and group in ('close now', 'other grasp')
    print(base, {k: round(v / 450, 2) for k, v in sorted(kinds.items())}, '| from home among the rest', round(home / 450, 2))
