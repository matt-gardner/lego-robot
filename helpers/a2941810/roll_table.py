"""Grasp windows per step by what they show and whether they teach the roll, as the trainer draws them. usage: roll_table.py RUN ...      files only"""
import json
import os
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

for run in sys.argv[1:]:
    argv = json.loads((ROOT / 'outputs' / run / 'prepared.json').read_text())['argv']
    at = lambda flag: len(argv) - 1 - argv[::-1].index(flag)
    last = lambda flag, kind=str, other=None: kind(argv[at(flag) + 1]) if flag in argv else other
    snap = Snapshot(Path(last('--corrections')))
    about = json.loads(Path(argv[at('--blind-grasps') + 1]).read_text())
    windows = CorrectionWindows(snap, last('--seed', int), last('--corrections-at-decision', float), last('--corrections-groups', int), last('--corrections-closing', float), last('--corrections-turned', int), last('--corrections-newest', float), last('--corrections-reserved'), last('--corrections-instead', json.loads))
    count = Counter()
    for _ in range(450):
        for key in windows.draw(16):
            if windows.command[key] != 'grasp':
                continue
            row, frame = about[snap.segments[snap.data[key][2]][0]['recording_id']], int(key.rsplit(':', 1)[1])
            seen, closes = row['seen'], row['closes']
            first = (closes if seen is None else seen) if row['blind'] else -1
            count['grasps'] += 1
            count['seen' if seen is not None and frame >= seen else 'not seen yet'] += 1
            count['roll not taught'] += frame < first
            count['not seen yet, roll taught'] += (seen is None or frame < seen) and frame >= first
            count['0.3 s before closing or later'] += closes is not None and frame > closes - 9
    print(run, {k: round(v / 450, 2) for k, v in sorted(count.items())})
