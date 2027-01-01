"""Is a staged run with turned scenes the other run and nothing else? usage: turn_check.py RUN LIKE STEPS       Files only.
Compares the settings, draws both runs' corrections and counts what the new windows ask for."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows


def last(run):
    found, key = {}, None
    for word in json.loads((ROOT / 'outputs' / run / 'prepared.json').read_text())['argv']:
        if word.startswith('--'):
            key = word
            found[key] = []
        elif key:
            found[key].append(word)
    return found


def windows(settings):
    one = lambda flag, kind=str: kind(settings[flag][0])
    snapshot = Snapshot(Path(one('--corrections')))
    return snapshot, CorrectionWindows(snapshot, one('--seed', int), one('--corrections-at-decision', float), one('--corrections-groups', int), one('--corrections-closing', float), one('--corrections-turned', int), one('--corrections-newest', float), None, one('--corrections-instead', json.loads))


new, like, steps = last(sys.argv[1]), last(sys.argv[2]), int(sys.argv[3])
for key in sorted(new.keys() | like.keys()):
    if new.get(key) != like.get(key):
        print(f'  {key} | {" ".join(like.get(key, ["-"]))[-90:]} -> {" ".join(new.get(key, ["-"]))[-260:]}')
print('settings that differ and should not:', sorted(k for k in new.keys() | like.keys() if new.get(k) != like.get(k) and k not in {'--output', '--training-state', '--corrections', '--corrections-batch', '--corrections-weight', '--corrections-workers', '--corrections-instead'}) or 'none')
snap, mine = windows(new)
_, theirs = windows(like)
size, usual = int(new['--corrections-batch'][0]), int(like['--corrections-batch'][0])
entries, view = snap.view.report['corrections'], snap.view
other, scenes, lies, need, sizes = 0, Counter(), Counter(), defaultdict(list), Counter()
turns = {}
for _ in range(steps):
    a, b = theirs.draw(usual), mine.draw(size)
    other += sum(x != y for x, y in zip(a, b))
    assert len(b) == len(set(b)) == size
    by = defaultdict(list)
    for key in b[usual:]:
        rid = mine.recording[key]
        by[entries[rid]['turned']].append(entries[rid]['stay'])
        lies[rid] += 1
        if rid not in turns:
            t = view.trajectory(view.report['recordings'][rid]['trajectory'])
            told, phase, tick = np.degrees(np.asarray(t['requested_joint_targets_rad'])[:, 4]), np.asarray(t['tick_phase']), entries[rid]['decision_tick']
            close = np.flatnonzero(phase[tick:] == 'close')
            turns[rid] = (abs(told[tick + close[0]] - told[max(tick - 1, 0)]), close[0] * .002) if len(close) else None
        if turns[rid]:
            need['stay' if entries[rid]['stay'] else 'turn'].append(turns[rid])
    for scene, sides in by.items():
        assert True in sides and False in sides, (scene, sides)
        scenes[scene] += 1
        sizes[len(sides)] += 1
print(f'{steps} batches: the first {usual} windows differ from {sys.argv[2]} in {other} places')
print('scenes in the set', len(mine.lies), '| drawn', len(scenes), 'of them, times:', dict(sorted(Counter(scenes.values()).items())), '| lies a scene', dict(sizes), '| recordings drawn', len(lies), 'times', dict(sorted(Counter(lies.values()).items())))
for side, rows in need.items():
    rows = np.array(rows)
    print(f'  {side}: {len(rows) / steps:.1f} a step | turn needed, degrees (10/50/90%) {np.percentile(rows[:, 0], (10, 50, 90)).round(1).tolist()} | seconds until it closes {np.percentile(rows[:, 1], (10, 50, 90)).round(2).tolist()}')
