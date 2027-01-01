"""How often did the winner's runs see the place corrections 05e6eddd lists (results/content-audit/endings-cover.json)? The trainer's draw replayed and checked against the moments it logged. usage: endings_drawn.py RUN ..."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

rows = {r['id']: r for r in json.loads((Path(os.environ['LEGO_PLANNER']) / 'results/content-audit/endings-cover.json').read_text())}
print('stages', dict(Counter(r['stage'] for r in rows.values())))
near = {i for i, r in rows.items() if r['stage'] == 'holding' and 5 <= r['up'] <= 50 and r['off'] < 35}
groups = {'in hand, 5-50 mm up, under 35 mm off': near, '  of these 0-5 off': {i for i in near if rows[i]['off'] < 5}, '  of these 5-16.5 off': {i for i in near if 5 <= rows[i]['off'] <= 16.5}, '  of these 16.5-35 off': {i for i in near if rows[i]['off'] > 16.5}, 'all in hand': {i for i, r in rows.items() if r['stage'] == 'holding'}, 'all listed': set(rows)}
for run in sys.argv[1:]:
    T = ROOT / 'outputs' / run / 'training'
    log, argv = json.loads((T / 'sft_training.json').read_text()), json.loads((T.parent / 'prepared.json').read_text())['argv']
    last = lambda flag, kind=str: kind(argv[len(argv) - 1 - argv[::-1].index(flag) + 1])
    snap = Snapshot(Path(last('--corrections')))
    windows = CorrectionWindows(snap, last('--seed', int), last('--corrections-at-decision', float), last('--corrections-groups', int), last('--corrections-closing', float), last('--corrections-turned', int), last('--corrections-newest', float))
    first = json.loads((T.parent / 'parent-receipt.json').read_text())['step']
    steps, alike, seen, decision = [s for s in log['steps'] if s['step'] > first], 0, Counter(), Counter()
    entries = snap.view.report['corrections']
    for step in steps:
        keys = windows.draw(16)
        alike += Counter(f'{windows.command[k]}, {windows.where[k]}' for k in keys) == Counter({k: v for k, v in step['corrections_moments'].items() if k not in ('groups', 'turned')})
        for key in keys:
            rid = snap.segments[snap.data[key][2]][0]['recording_id']
            seen[rid] += 1
            decision[rid] += int(key.rsplit(':', 1)[1]) == entries[rid]['decision_frame']
    held = set(snap.view.report['recordings'])
    print(f'{run}: {len(steps)} steps, draw fits the log in {alike}; places in the set', sum(r['command'] == 'place' for r in snap.view.report['recordings'].values()))
    for name, ids in groups.items():
        used = [seen[i] for i in ids & held]
        print(f'   {name:38} listed {len(ids):5} | in the set {len(ids & held):5} | windows drawn {sum(used):5} = {sum(used) / len(steps):.2f} per step, {sum(decision[i] for i in ids & held) / len(steps):.2f} from the decision itself | recordings seen at all {sum(n > 0 for n in used)}')
