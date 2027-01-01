"""What do the DRAWN push examples teach? Corrections by the trainer's own drawing with B's settings, recordings from what B's continuation drew. CPU only.
Each example by its first moment: piece not moved yet (does the example's 1.7 s contain the first contact?), being pushed, short of the goal with another stroke to come, or finished (no movement of the piece to come)."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path[:0] = ['/Users/matt/lego-robot-next/src']
import numpy as np

from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
from so101.trajectory_data import load_trajectory

ROOT, STEPS, MOVE = Path(os.environ['LEGO_ROOT']), 450, .002
opened, ends = {}, []


def track(folder):
    if folder not in opened:
        t = load_trajectory(folder)
        place = np.asarray(t['body_poses_xyz_wxyz'])[:, t.command['target_index'], :2]
        moving = np.r_[np.linalg.norm(place[3:] - place[:-3], axis=1) > .001, [False] * 3]  # 1 mm in a tenth of a second.
        phase = np.asarray(t['phase']).astype(str)
        opened[folder] = place, moving, phase
        ends.append(np.linalg.norm(place[-1] - np.asarray(t.command['goal_xy'], float)) * 1e3 if t.command.get('goal_xy') else np.nan)
    return opened[folder]


def kind(folder, frame):
    place, moving, _ = track(folder)
    before, after = moving[:frame].any(), np.flatnonzero(moving[frame:])
    if moving[frame]:
        return 'being pushed'
    if not len(after):
        return 'finished, nothing to come' if before else 'never moves'
    soon = after[0] <= 50
    if before:
        return 'between strokes, next within 1.7 s' if soon else 'between strokes, next later'
    return 'before contact, contact within 1.7 s' if soon else 'before contact, contact later'


def show(name, counts):
    n = sum(counts.values())
    print(name, n)
    for k, v in counts.most_common():
        print(f'   {v / n:6.1%}  {k}')


s = Snapshot(ROOT / 'data/corrections/round-4-B/sft')
w = CorrectionWindows(s, seed=61000, at_decision=.8, groups=2, closing=.5, turned=0, newest=.5)
drawn, starts = Counter(), {}
for _ in range(STEPS):
    for key in w.draw(16):
        if w.command[key] == 'push':
            folder = s.segments[s.data[key][2]][0]['dense_recording']
            k = kind(folder, int(key.rsplit(':', 1)[1]))
            drawn[k] += 1
show('corrections, pushes drawn', drawn)
print('   phases', Counter(p for v in opened.values() for p in set(v[2])).most_common(12), '| end of the piece from its goal, mm, median', round(float(np.nanmedian(ends)), 1))
opened.clear()
s, own = Snapshot(ROOT / 'data/sft'), Counter()
for line in open(ROOT / 'outputs/entity-sft-corrections-4-weaker-pull/training/windows.jsonl'):
    for key, _, command, *_ in json.loads(line)['windows']:
        if command == 'push':
            own[kind(s.segments[s.data[key][2]][0]['dense_recording'], int(key.rsplit(':', 1)[1]))] += 1
show('recordings, pushes drawn', own)
strokes = []
for place, moving, _ in opened.values():
    runs = np.flatnonzero(np.diff(np.r_[0, moving.astype(int)]) == 1)
    stops = np.flatnonzero(np.diff(np.r_[moving.astype(int), 0]) == -1)
    n = 1 + sum(a - b > 15 for a, b in zip(runs[1:], stops)) if len(runs) else 0  # Strokes at least half a second apart.
    strokes.append(n)
print('   strokes per recording', sorted(Counter(strokes).items()))
