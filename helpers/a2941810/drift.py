"""How far has a model drifted on ordinary windows? Joint error on the stored held-out windows per command, spread of the turn where the hand is right. usage: drift.py NAME=WEIGHTS-BELOW-OUTPUTS ...     GPU, no rendering."""
import json
import os
from pathlib import Path
import pickle
import sys
import time

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np
import torch

from so101.control_model import dense_validation as d
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

d.BATCH = 8
made = object.__new__(d.DenseValidationPanel)
made.cache, made.members, made.commands = pickle.loads((W / 'panels-seen/held-exact.pkl').read_bytes())
ready, found = {name: pickle.loads((W / f'panels-seen/{name}.pkl').read_bytes()) for name in ('steady', 'goal-far', 'goal-near')}, {}
for label, weights in (word.split('=') for word in sys.argv[1:]):
    began = time.time()
    policy, config, statistics = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.eval()
    made.ds = type('Statistics', (), dict(normalization=lambda self: statistics))()
    with torch.no_grad():
        sampled, recorded = made.sampled_actions(policy, config, 'mps', 'blind', (1., 1., .1), 0)
        a = d.action_error(np.abs(sampled - recorded), made.commands)
        own = found[label] = dict(all=round(a['arm_degrees'], 2), **{k: round(v['arm_degrees'], 2) for k, v in a['by_command'].items()})
        for name, panel in ready.items():
            scores = panel.evaluate(policy, config, 'mps', 'blind', (1., 1., .1), statistics, batch=16)
            own[name] = {k: round(v, 3) for k, v in scores.items() if isinstance(v, float)}
    print(f'{label} | joint error in degrees, held-out windows ({len(made.cache)}) and panels:', json.dumps(own), f'| {time.time() - began:.0f} s', flush=True)
    del policy
    torch.mps.empty_cache()
