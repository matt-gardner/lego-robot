"""What a step's 16 corrections teach, winner against another set with its settings, drawn as the trainer will. usage: step_table.py RUN [STEPS=450]      RUN: a staged run; one process, files only.
stay / turn: grasps with the piece in view, 0.3 s or more before the jaws close, with under 5 or over 15 degrees of roll still to go. Home: 5 s or more before the jaws close."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']  # Draws like code-endings for one rule, and also knows several.
import numpy as np

from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
from so101.trajectory_data import load_trajectory

STEPS, sizes, rolls = int(sys.argv[2]) if len(sys.argv) > 2 else 450, {}, {}
for run in ('clean-corrections', sys.argv[1]):
    argv = json.loads((ROOT / 'outputs' / run / 'prepared.json').read_text())['argv']
    last = lambda flag, kind=str, other=None: kind(argv[len(argv) - 1 - argv[::-1].index(flag) + 1]) if flag in argv else other
    store = Path(last('--corrections'))
    snap = Snapshot(store)
    entries, rows = snap.view.report['corrections'], snap.view.report['recordings']
    about = json.loads(Path(argv[len(argv) - 1 - argv[::-1].index('--blind-grasps') + 1]).read_text())
    windows = CorrectionWindows(snap, last('--seed', int), last('--corrections-at-decision', float), last('--corrections-groups', int), last('--corrections-closing', float), last('--corrections-turned', int), last('--corrections-newest', float), last('--corrections-reserved'), last('--corrections-instead', json.loads))
    count, sets, used, moments = Counter(), Counter(), Counter(), Counter()
    for _ in range(STEPS):
        for key in windows.draw(16):
            rid, frame = snap.segments[snap.data[key][2]][0]['recording_id'], int(key.rsplit(':', 1)[1])
            command, pile = windows.command[key], rows[rid]['trajectory'].split('/')[0]
            count[command] += 1
            moments[f'{command}, {windows.where[key]}'] += 1
            if command == 'place':
                sets[f"place: {entries[rid].get('newest', 'older')}"] += 1
                used[entries[rid].get('newest', 'older'), rid] += 1
            if command != 'grasp':
                continue
            if pile not in sizes:
                sizes[pile] = len(json.loads((ROOT / 'data/piles' / pile / 'pile.json').read_text())['final_poses_xyzwxyz'])
            count['grasps on 40+'] += sizes[pile] >= 40
            count['grasps on 80+'] += sizes[pile] >= 80
            sets[entries[rid].get('newest', 'older')] += 1
            used[entries[rid].get('newest', 'older'), rid] += 1
            a = about.get(rid)
            if a is None or a['closes'] is None:
                continue
            count['from home'] += a['closes'] - frame >= 75
            if a['seen'] is None or not a['seen'] <= frame <= a['closes'] - 9:
                continue
            if rid not in rolls:
                rolls[rid] = np.degrees(np.array(load_trajectory(store.parent / 'trajectories' / rows[rid]['trajectory'])['joint_positions_rad'])[:, 4])
            left = abs(rolls[rid][min(a['closes'], len(rolls[rid]) - 1)] - rolls[rid][frame])
            count['stay' if left < 5 else 'turn' if left > 15 else 'between'] += 1
    print(run, {k: round(v / STEPS, 2) for k, v in count.items()}, '| stay : turn', round(count['stay'] / count['turn'], 2))
    print('   windows by set', {k: round(v / STEPS, 2) for k, v in sorted(sets.items())})
    print('   by moment', {k: round(v / STEPS, 2) for k, v in sorted(moments.items())})
    for name in sorted({s for s, _ in used}):
        if any(part in name for part in ('heap', 'grasp-closing', 'place-pairs', 'dagger', 'rehearsal')):
            times = [n for (s, _), n in used.items() if s == name]
            whole = sum(e.get('newest') == name for e in entries.values())
            print(f'   {name}: {len(times)} of {whole} recordings come up, {np.mean(times):.1f} times on average, at most {max(times)}')
