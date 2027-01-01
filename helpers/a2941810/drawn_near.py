"""How far from its grasp does a DRAWN grasp example begin? Corrections by the trainer's own drawing with B's settings, recordings from what B's continuation really drew. CPU only.
Distance: the hand's grasp point at the example's first moment to where it is when its jaws next begin to close; 'closing or later' if no closing begins after it."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path[:0] = ['/Users/matt/lego-robot-next/src']
import numpy as np

from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

ROOT, STEPS = Path(os.environ['LEGO_ROOT']), 450
opened = {}


def begins(folder, frame):
    if folder not in opened:
        t = load_trajectory(folder)
        phase, robot = np.asarray(t['phase']).astype(str), robot_of(t)
        starts = [i for i in range(len(phase)) if phase[i].startswith('clos') and (i == 0 or not phase[i - 1].startswith('clos'))]
        opened[folder] = np.array([robot.hand(q) for q in np.asarray(t['joint_positions_rad'], float)]) * 1e3, starts, set(phase)
    hands, starts, _ = opened[folder]
    after = [i for i in starts if i >= frame]
    if not after:
        return 'closing or later'
    if after[0] - frame <= 1:
        return 'closes at once'
    d = np.linalg.norm(hands[frame] - hands[after[0]])
    return 'within 5 mm' if d <= 5 else '5 to 20 mm' if d <= 20 else '20 to 40 mm' if d <= 40 else 'further'


def show(name, counts):
    n = sum(counts.values())
    print(name, n, {k: f'{counts[k] / n:.1%}' for k in ('closes at once', 'within 5 mm', '5 to 20 mm', '20 to 40 mm', 'further', 'closing or later')}, flush=True)


s = Snapshot(ROOT / 'data/corrections/round-4-B/sft')
entries = s.view.report['corrections']
w = CorrectionWindows(s, seed=61000, at_decision=.8, groups=2, closing=.5, turned=0, newest=.5)
drawn, commands = Counter(), Counter()
for _ in range(STEPS):
    for key in w.draw(16):
        commands[w.command[key]] += 1
        if w.command[key] == 'grasp':
            drawn[begins(s.segments[s.data[key][2]][0]['dense_recording'], int(key.rsplit(':', 1)[1]))] += 1
print('corrections, 16 a step:', dict(commands), '| phases', set().union(*(v[2] for v in opened.values())))
show('corrections, grasps', drawn)
s = Snapshot(ROOT / 'data/sft')
own, commands = Counter(), Counter()
for line in open(ROOT / 'outputs/entity-sft-corrections-4-weaker-pull/training/windows.jsonl'):
    for key, _, command, *_ in json.loads(line)['windows']:
        commands[command] += 1
        if command == 'grasp':
            own[begins(s.segments[s.data[key][2]][0]['dense_recording'], int(key.rsplit(':', 1)[1]))] += 1
print('recordings, 32 a step:', dict(commands))
show('recordings, grasps', own)
