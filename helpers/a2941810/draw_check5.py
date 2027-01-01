"""What will the round draw? The trainer's own drawing over 450 steps, without pictures. usage: draw_check.py SET"""
from collections import Counter
import os
from pathlib import Path
import sys
import time

sys.path[:0] = [os.environ.get('CODE', '/Users/matt/lego-robot-next') + '/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

began = time.time()
s = Snapshot(Path(os.environ['LEGO_ROOT']) / 'data/corrections' / sys.argv[1] / 'sft')
groups_wanted, share, PER, TURNED, STEPS = int(os.environ.get('GROUPS_', 2)), float(os.environ.get('NEWEST', .5)), int(os.environ.get('PER', 16)), int(os.environ.get('TURNED', 1)), int(os.environ.get('STEPS', 450))
print('groups', groups_wanted, 'newest', share, 'per step', PER, 'turned scenes', TURNED, 'steps', STEPS)
w = CorrectionWindows(s, seed=61000, at_decision=.8, groups=groups_wanted, closing=float(os.environ.get('CLOSING', .5)), turned=TURNED, newest=share)
if os.environ.get('SETS'):
    w.set_weights = {**w.set_weights, **{k: float(v) for k, v in (part.split('=') for part in os.environ['SETS'].split())}}
print(f'opened in {time.time() - began:.0f} s, {len(s.data)} windows')
entries, sets, moments, commands, scenes, groups, used = s.view.report['corrections'], Counter(), Counter(), Counter(), Counter(), Counter(), set()
closing, twins, pairs = Counter(), {}, 0
for _ in range(STEPS):
    keys = w.draw(PER)
    assert len(set(keys)) == PER
    shared = {state: n for state, n in Counter(map(w.state_of.get, keys)).items() if state and n > 1}
    scenes[sum(str(state).startswith('turned ') for state in shared)] += 1
    groups[sum(not str(state).startswith('turned ') for state in shared)] += 1
    states = Counter()
    for key in keys:
        entry = entries[s.segments[s.data[key][2]][0]['recording_id']]
        states[entry.get('closing_state')] += 1
        if entry.get('stay') is not None:
            twins[w.state_of.get(key)] = twins.get(w.state_of.get(key), 0) + 1
    closing.update({k: v for k, v in states.items() if k})
    pairs += any(n > 1 and str(state).startswith('turned ') for state, n in shared.items())
    for key in keys:
        rid = s.segments[s.data[key][2]][0]['recording_id']
        used.add(rid)
        sets[entries[rid].get('newest', 'older')] += 1
        moments[w.command[key], entries[rid]['moment']] += 1
        commands[w.command[key]] += 1
print('per step: twins', round(pairs / STEPS, 2), {k: round(v / STEPS, 2) for k, v in closing.items()}, '| twins used', len(twins))
total = sum(sets.values())
for title, count in (('sets', sets), ('commands', commands), ('moments', moments)):
    print(title, {str(k): f'{v / total:.1%}' for k, v in count.most_common()})
print('turned scenes per step', dict(scenes), '| other states with several targets per step', dict(groups), '| recordings drawn', len(used), 'of', len(entries))
