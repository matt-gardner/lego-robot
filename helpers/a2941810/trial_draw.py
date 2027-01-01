"""Trial draw of a swap rule on a set that exists, without staging a run. usage: trial_draw.py RUN KINDS.json      RUN: a staged swap run; files only"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

argv = json.loads((ROOT / 'outputs' / sys.argv[1] / 'prepared.json').read_text())['argv']
last = lambda flag, kind=str: kind(argv[len(argv) - argv[::-1].index(flag)])
snap, rule = Snapshot(Path(last('--corrections'))), last('--corrections-instead', json.loads)
rule['swap']['kinds'] = str(Path(sys.argv[2]).resolve())
make = lambda rule: CorrectionWindows(snap, last('--seed', int), last('--corrections-at-decision', float), last('--corrections-groups', int), last('--corrections-closing', float), last('--corrections-turned', int), last('--corrections-newest', float), None, rule)
new, old = make(rule), make(dict(swap=dict(rule['swap'], count=1, limit=1, kinds=str(Path(__file__).parent / 'kinds-none.json'))))
entries = snap.view.report['corrections']
count, fresh = Counter(), Counter()
for _ in range(450):
    for a, b in zip(old.draw(16), new.draw(16), strict=True):
        kind = new.command[b], new.kind_of(b)
        assert a == b or (new.command[a], new.kind_of(a)) == kind
        count[kind] += 1
        fresh[kind] += entries[new.recording[b]].get('newest') in rule['swap']['sets']
print('swapped a step', round(sum(new.used.values()) / 450, 2))
for kind in sorted(count, key=str):
    print(f"  {' '.join(map(str, kind)):24} {count[kind] / 450:5.2f} new {fresh[kind] / 450:5.2f}")
stock = [rid for rid, entry in entries.items() if entry.get('newest') in rule['swap']['sets']]
command = snap.view.report['recordings']
for name in ('grasp', 'place', 'push'):
    print(name, 'draws each: recordings', dict(sorted(Counter(new.used[rid] for rid in stock if command[rid]['command'] == name).items())))
