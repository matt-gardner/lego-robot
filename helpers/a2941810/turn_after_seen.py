"""How much the wrist still turns once the piece is in view, in what each set teaches: windows from `seen` until the jaws close, turn within the next second.
usage: turn_after_seen.py      one process, reads joint angles only. A sample of grasps per set, same number."""
import json
import os
from pathlib import Path
import sys

import numpy as np

W, DATA = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data'
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from so101.sft_view import current
from so101.trajectory_data import load_trajectory

sets = {'ordinary, before': ('sft-audited-20261226', 'blind-of-g/ordinary.json', DATA / 'trajectories'),
        'ordinary, look first': ('ordinary-look-first-20261227/sft', 'blind-ordinary-look-first-20261227/ordinary.json', None),
        'corrections, before': ('corrections/round-4-B-without-faulty/sft', 'blind-of-g/corrections.json', None),
        'corrections, look first': ('corrections/round-4-B-look-first/sft', 'blind-round-4-B-look-first.json', None)}
rng = np.random.default_rng(0)
for name, (store, turns, folder) in sets.items():
    store = DATA / store
    rows = json.loads((store / 'revisions' / current(store) / 'collection.json').read_text())['recordings']
    about = json.loads((W / turns).read_text())
    use = sorted(rid for rid, row in rows.items() if row['command'] == 'grasp' and rid in about and about[rid]['seen'] is not None and about[rid]['closes'] is not None and about[rid]['closes'] - about[rid]['seen'] > 15)
    use = [use[i] for i in rng.permutation(len(use))[:500]]
    first, every = [], []
    for rid in use:
        a = about[rid]
        t = load_trajectory((folder or store.parent / 'trajectories') / rows[rid]['trajectory'])
        q = np.degrees(np.array(t['joint_positions_rad'])[:, 4])
        rate = 1 / float(np.median(np.diff(np.array(t['time_s'])[:50])))
        step = round(rate)
        begin = max(a['seen'], a['start'])
        turn = [abs(q[min(i + step, len(q) - 1)] - q[i]) for i in range(begin, a['closes'])]
        if not turn:
            continue
        first.append(abs(q[a['closes']] - q[begin]))  # What is left to turn when the piece comes into view.
        every += turn
    first, every = np.array(first), np.array(every)
    print(f'{name:24} {len(first)} grasps, {rate:.0f} frames a second | left to turn when seen: median {np.median(first):.0f}, under 10 degrees {np.mean(first < 10):.0%} | windows from then until the jaws close {len(every)}: turn under 3 degrees within 1 s {np.mean(every < 3):.0%}, over 10 {np.mean(every > 10):.0%}', flush=True)
