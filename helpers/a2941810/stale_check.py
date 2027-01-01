"""In how many moments would the told direction be wrong while the piece is in the picture? CPU, light, no rendering.

'In the picture' is the piece's origin inside the frame; what covers it is ignored. Frames count equally. usage: stale_check.py
"""
import json
from pathlib import Path
import sys

sys.path[:0] = ['/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-seen/src']
import numpy as np
from so101.control_model.seen_command import FOCAL, HEIGHT, WIDTH, IN_HAND, Belief, Errors, between_jaws, camera_frame
from so101.control_model.seen_scene import jaws_of, wrist_rig
from so101.trajectory_data import load_trajectory

R = Path('/Volumes/App Storage/lego-robot-data/data')
rig = wrist_rig()
cur = lambda s: json.loads((s / 'revisions' / json.loads((s / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
rng = np.random.default_rng(1)
sets = {'ordinary': (cur(R / 'sft-audited-20261226'), R / 'trajectories'),
        'corrections': (cur(R / 'corrections/all-corrections-1/sft'), R / 'corrections/all-corrections-1/trajectories')}
CASES = {'hidden 0': Errors(), 'hidden 40': Errors(hidden_mm=40), 'hidden 60': Errors(hidden_mm=60), 'hidden 80': Errors(hidden_mm=80),
         'hidden 60 loss .5': Errors(hidden_mm=60, loss_s=.5), 'hidden 60 place 5 turn 1': Errors(hidden_mm=60, place_mm=5, turn_deg=1)}
unit = lambda a: a / np.linalg.norm(a)
print('share of moments with the piece in the picture and the told direction more than 5 / 10 degrees off')
for name, (report, root) in sets.items():
    kinds = {}
    for row in report['recordings'].values():
        kinds.setdefault(row['command'], []).append(row['trajectory'])
    for kind, rows in sorted(kinds.items()):
        wrong, seen, total = {k: [] for k in CASES}, 0, 0
        for number, i in enumerate(rng.choice(len(rows), min(50, len(rows)), replace=False)):
            t = load_trajectory(root / rows[i])
            links, pieces = t['arm_poses_xyz_wxyz'][:, rig['link']], t['body_poses_xyz_wxyz'][:, t.command['target_index']]
            measured, told = jaws_of(t)
            frames = [camera_frame(link, rig) for link in links]
            true = np.array([(p[:3] - o) @ a for p, (o, a) in zip(pieces, frames)])
            with np.errstate(divide='ignore', invalid='ignore'):
                inside = (true[:, 2] > .001) & (abs(true[:, 0] / true[:, 2]) * FOCAL < WIDTH / 2) & (abs(true[:, 1] / true[:, 2]) * FOCAL < HEIGHT / 2)
            seen, total = seen + inside.sum(), total + len(links)
            for case, errors in CASES.items():
                belief, shift = Belief(float(t.joint_limits[5, 0]), errors), np.random.default_rng(number).normal(size=3) * errors.place_mm / 1e3
                for f, (o, a) in enumerate(frames):
                    belief.step(pieces[f], between_jaws(links[f], rig), measured[f], told[f])
                    if inside[f]:
                        said = IN_HAND if belief.held else (belief.place[:3] + shift - o) @ a
                        wrong[case].append(np.degrees(np.arccos(np.clip(unit(said) @ unit(true[f]), -1, 1))))
        print(f'{name:11} {kind:6} in the picture {seen / total:4.0%} | ' + ' | '.join(
            f'{case}: {(np.array(w) > 5).sum() / total:5.1%} / {(np.array(w) > 10).sum() / total:5.1%}' for case, w in wrong.items()), flush=True)
