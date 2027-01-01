"""The panel of steady turns: the starts of the 106 whose hand is turned well already (planner turns < 10 degrees within 1.7 s), from the inputs the player saved. Only a stop line, never for choosing weights. CPU. usage: steady_panel.py"""
import json
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Users/matt/lego-robot-next/src']
import numpy as np
import torch

from so101.same_state import SteadyTurn
from so101.trajectory_data import load_trajectory

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
F, found = W / 'validation/r2-old', {}
template = pickle.loads((W / 'panels/plans-EVALUATION-ONLY-far.pkl').read_bytes())[0]['sample']
for r in map(json.loads, open(F / 'attempts.jsonl')):
    if r['start'] in found or not r['late']:
        continue
    t, z = load_trajectory(ROOT / 'data/trajectories' / r['trajectory']), np.load(F / 'decisions' / f"{r['attempt']}.npz")
    told, tick = np.asarray(t['requested_joint_targets_rad']), r['outcome']['late_start']['tick']
    teacher = told[np.minimum(tick + np.rint(np.arange(1, 51) / 30 / .002).astype(int) - 1, len(told) - 1)]
    if np.degrees(np.abs(teacher[:, 4] - z['applied_before_rad'][0, 4])).max() >= 10:
        continue
    sample = dict(template, images=torch.from_numpy(z['images'][0]), roles=[str(x) for x in z['roles'][0]], task=t.command['phrase'] if 'phrase' in t.command and template['task'] != 'push' else 'grasp',
                  **{k: torch.from_numpy(np.asarray(z[k][0])) for k in ('history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')})
    found[r['start']] = sample, 7000 + 100 * len(found), t.joint_limits
panel = SteadyTurn(*zip(*found.values()), draws=8)
(W / 'panels/steady.pkl').write_bytes(pickle.dumps(panel))
print(len(found), 'states', panel.samples[0]['images'].dtype, panel.samples[0]['task'])
