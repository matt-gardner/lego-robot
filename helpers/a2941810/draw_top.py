"""Which single corrections come up very often in the big run, and out of how small a pool. usage: draw_top.py SET [DROP.txt ...]; CPU, writes nothing"""
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [str(ROOT / 'outputs/scratch-a2941810/code-mask/src')]
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

snap = Snapshot(ROOT / 'data/corrections' / sys.argv[1] / 'sft')
out = {line.strip().split('/')[-1] for path in sys.argv[2:] for line in Path(path).read_text().splitlines() if line.strip()}
report = snap.view.report
gone = {rid for rid, row in report['recordings'].items() if row['trajectory'].split('/')[1] in out}
entries = {rid: e for rid, e in report['corrections'].items() if rid not in gone}
report['corrections'] = entries
report['set_weights'] = {k: v for k, v in (report.get('set_weights') or {}).items() if k in {e.get('newest') for e in entries.values()}}
print('set weights', report['set_weights'])
rid_of = {segment: about[0]['recording_id'] for segment, about in snap.segments.items()}
snap.data = {k: v for k, v in snap.data.items() if rid_of[v[2]] not in gone}
w = CorrectionWindows(snap, seed=61000, at_decision=.8, groups=4, closing=.2, turned=2, newest=.5)
drawn, windows, pools = Counter(), defaultdict(Counter), defaultdict(Counter)
real = w._next
last = []


def spy(kind):
    before = {name: len(queue) for name, queue in w.queue.items()}
    result = real(kind)
    name = next(n for n, q in w.queue.items() if len(q) != before.get(n, 0) or n not in before) if True else ''
    last.append(name)
    return result


for _ in range(2000):
    for key in w.draw(32):
        rid = rid_of[snap.data[key][2]]
        drawn[rid] += 1
        windows[rid][key] += 1
for rid, n in drawn.most_common(25):
    row, e = report['recordings'][rid], entries[rid]
    print(f"{n:4} times, {len(windows[rid]):3} different windows, most the same {windows[rid].most_common(1)[0][1]:3} | {row['trajectory'].split('/')[1][:14]} {row['command']:5} {e['moment']:16} {e.get('newest', 'older')} | same state {bool(e.get('same_state'))} turned {bool(e.get('turned'))}")
print('\nsmall pools: attempts or states per command and moment')
for kind, commands in sorted(w.pools.items()):
    for command, moments in commands.items():
        small = {m: len(pool) for m, pool in moments.items() if len(pool) < 15}
        if small:
            print('  ', kind, '/', command, small, 'of', {m: len(p) for m, p in moments.items() if m not in small})
