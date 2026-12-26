"""Scenes with a turned piece drawn for scoring during a training. usage: draw_scenes.py SET N OUT.json

At random with a fixed seed, one a pile, from the scenes with at least three answers. They stay in the set: beside the evaluation scenes they show
whether a model only learns its examples by heart.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

scenes = defaultdict(list)
for path in sorted(Path(sys.argv[1]).glob('trajectories/*/traj_*/trajectory.json')):
    doc = json.loads(path.read_text())
    scenes[doc['correction']['turned']['id']].append(f"{doc['pile_id']}/{doc['trajectory_id']}")
fit = sorted(scene for scene, own in scenes.items() if len(own) >= 3)
chosen, piles = [], set()
for i in np.random.default_rng(1226).permutation(len(fit)):
    pile = scenes[fit[i]][0].split('/')[0]
    if pile not in piles and len(chosen) < int(sys.argv[2]):
        chosen.append(fit[i])
        piles.add(pile)
Path(sys.argv[3]).write_text(json.dumps({scene: scenes[scene] for scene in sorted(chosen)}, indent=1))
print(len(chosen), 'scenes of', len(fit), 'with at least three answers;', sum(len(scenes[scene]) for scene in chosen), 'recordings')
