"""The diff of a swapped round against the winner, line for line. Fails on any difference that is not meant. usage: swap_check.py RUN [STEPS=450]      files only
1. The trainer's settings, last value of each flag. 2. The roll lists. 3. The batches: the winner's draw next to this run's, window by window, by command, kind and roll."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT, RUN, STEPS = Path(os.environ['LEGO_ROOT']), sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 450
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

WINNER = 'clean-corrections'
MEANT = {'--output', '--training-state', '--corrections', '--corrections-instead', '--blind-grasps', '--seen-frames', '--validation-from', '--stop-at', '--keep-states', '--validation-interval'}  # The scoring in between changes nothing: it puts weights and random numbers back exactly.
MEANT |= set(os.environ.get('ALSO_MEANT', '').split())
prepared = {run: json.loads((ROOT / 'outputs' / run / 'prepared.json').read_text()) for run in (WINNER, RUN)}


def flags(run):
    found, flag = {}, None
    for word in prepared[run]['argv']:
        if word.startswith('--'):
            flag, found[word] = word, []
        elif flag:
            found[flag].append(word)
    return found


old, new = flags(WINNER), flags(RUN)
differ = [flag for flag in sorted(old.keys() | new.keys()) if old.get(flag) != new.get(flag)]
for flag in differ:
    print(' ', flag, '|', ' '.join(old.get(flag) or ['-'])[-90:], '->', ' '.join(new.get(flag) or ['-'])[-260:])
environment = {k for k in prepared[WINNER]['env'].keys() | prepared[RUN]['env'].keys() if prepared[WINNER]['env'].get(k) != prepared[RUN]['env'].get(k)} - {'PYTHONPATH'}  # The code's folder: code-closing, whose trainer differs from code-seen only in the draw.
print('settings that differ and should not:', sorted(set(differ) - MEANT) or 'none', '| environment that differs:', sorted(environment) or 'none')

lists = {run: [json.loads(Path(p).read_text()) for p in f['--blind-grasps']] for run, f in ((WINNER, old), (RUN, new))}
changed = [sum(a[rid] != b[rid] for rid in a if rid in b) for a, b in zip(lists[WINNER], lists[RUN])]
heldout = [Path(f['--seen-frames'][0]).read_bytes() for f in (old, new)]
print('roll lists: old lines changed', changed, '| new lines', [len(b.keys() - a.keys()) for a, b in zip(lists[WINNER], lists[RUN])], '| lines of recordings that are not in the set, left out', [len(a.keys() - b.keys()) for a, b in zip(lists[WINNER], lists[RUN])], '| held-out list the same:', heldout[0] == heldout[1])


def windows(f):
    snap, get = Snapshot(Path(f['--corrections'][0])), lambda flag, kind=str, other=None: kind(f[flag][0]) if flag in f else other
    return snap, CorrectionWindows(snap, get('--seed', int), get('--corrections-at-decision', float), get('--corrections-groups', int), get('--corrections-closing', float), get('--corrections-turned', int), get('--corrections-newest', float), get('--corrections-reserved'), get('--corrections-instead', json.loads))


(snap0, first), (snap1, second) = windows(old), windows(new)
swap, entries = json.loads(new['--corrections-instead'][0])['swap'], snap1.view.report['corrections']
rid = lambda snap, key: snap.segments[snap.data[key][2]][0]['recording_id']
frame = lambda key: int(key.rsplit(':', 1)[1])
kinds, rolls, bad, swapped, by = {WINNER: Counter(), RUN: Counter()}, {WINNER: Counter(), RUN: Counter()}, 0, 0, Counter()


def roll(run, name, key):
    row = lists[run][0].get(name)
    return None if row is None else 'roll taught' if not row['blind'] or frame(key) >= (row['closes'] if row['seen'] is None else row['seen']) else 'roll not taught'


batches, size = swap.get('skip', (0, 16))  # This run goes on where the winner's draw ended.
for _ in range(batches):
    first.draw(size)
for _ in range(STEPS):
    was, now = first.draw(16), second.draw(16)
    for a, b in zip(was, now, strict=True):
        name0, name1 = rid(snap0, a), rid(snap1, b)
        fresh = entries[name1].get('newest') in swap['sets']
        kind0, kind1 = (first.command[a], second.kind_of(a)), (second.command[b], second.kind_of(b))
        bad += not (a == b or fresh and kind0 == kind1)
        swapped += a != b
        kinds[WINNER][kind0] += 1
        kinds[RUN][kind1] += 1
        rolls[WINNER][roll(WINNER, name0, a)] += 1
        rolls[RUN][roll(RUN, name1, b)] += 1
        if fresh:
            by[kind1] += 1
print(f'{STEPS} batches of 16: {swapped / STEPS:.2f} windows swapped a step; windows that differ in another way: {bad}')
for kind in sorted(kinds[WINNER] | kinds[RUN], key=str):
    print(f"  {' '.join(map(str, kind)):20} winner {kinds[WINNER][kind] / STEPS:5.2f}  this {kinds[RUN][kind] / STEPS:5.2f}  of it new {by[kind] / STEPS:5.2f}")
for run in (WINNER, RUN):
    print(' ', run, {str(k): round(v / STEPS, 2) for k, v in rolls[run].items() if k})
stock = [name for name, entry in entries.items() if entry.get('newest') in swap['sets']]
print('new recordings', len(stock), '| drawn', dict(sorted(Counter(second.used[name] for name in stock).items())), '(times: recordings)')
assert not (set(differ) - MEANT or environment or any(changed) or bad or heldout[0] != heldout[1]), 'a difference that is not meant'
