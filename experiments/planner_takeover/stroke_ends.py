"""At the end of each stroke of the recordings the pushes began from: where is the hand? usage: stroke_ends.py DATA COURSE.json"""
import json
from pathlib import Path
import sys

import numpy as np

from pushes_course import ROBOT, Scene, demo_recorder, load_trajectory, planner

DATA, ROOT = Path(sys.argv[1]), Path('/mnt/data/lego-planner-takeover')
demo_recorder.engine(wheels=DATA / 'engine')
arm, ends = planner.Arm(str(DATA / 'robot' / ROBOT)), []
for row in json.loads(Path(sys.argv[2]).read_text())['rows']:
    attempt = next(a for a in map(json.loads, (ROOT / row['folder'] / 'attempts.jsonl').read_text().splitlines()) if a['attempt'] == row['attempt'])
    recording = load_trajectory(DATA / 'trajectories' / attempt['trajectory'], piles=DATA / 'piles', robots=DATA / 'robot')
    scene, phases = Scene(arm, recording), recording['phase']
    for i in np.flatnonzero((phases[:-1] == 'push') & (phases[1:] != 'push')):
        begin = i - int(np.argmax(phases[i::-1] != 'push')) + 1
        start = scene.look(recording['joint_positions_rad'][begin], recording['body_poses_xyz_wxyz'][begin, scene.target])
        now = scene.look(recording['joint_positions_rad'][i], recording['body_poses_xyz_wxyz'][i, scene.target])
        way = scene.goal - start['centre']
        ahead = float((now['hand'][:2] - now['centre']) @ way / np.linalg.norm(way) * 1e3)  # Along the stroke; positive is past the middle of the piece.
        ends.append((ahead, now['height'], now['left'], now['gap']))
ends = np.array(ends)
print(len(ends), 'strokes; hand past the middle of the piece at the end in', int((ends[:, 0] > 0).sum()), '; ahead mm 5/50/95%', np.percentile(ends[:, 0], [5, 50, 95]).round(1).tolist(), '; height', np.percentile(ends[:, 1], [5, 50, 95]).round(1).tolist(), '; left to go', np.percentile(ends[:, 2], [5, 50, 95]).round(1).tolist())
