"""The two panels exactly as a run scores them, on the CPU and cut to a few examples: does the call work with real weights and real files?"""
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-turned/src', '/Users/matt/lego-robot-turned/scripts']
import torch
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

torch.set_num_threads(4)
W = Path(__file__).parent
policy, config, statistics = load_entity_checkpoint(Path(os.environ['LEGO_ROOT']) / 'outputs/entity-sft-corrections-2-same-model/training', 'cpu')
policy.float()
before = {name: value.clone() for name, value in policy.named_parameters() if value.requires_grad}
for name in ('training', 'validation'):
    panel = pickle.loads((W / f'panels/{name}.pkl').read_bytes())
    print(name, len(panel.samples), 'examples,', len(set(panel.states)), 'scenes,', len(set(panel.piles)), 'piles,', panel.draws, 'draws', flush=True)
    count = sum(state in set(panel.states[:1]) for state in panel.states)
    for key, value in vars(panel).items():
        if isinstance(value, list) and len(value) == len(panel.states) and key != 'states':
            setattr(panel, key, value[:count])
    panel.states, panel.draws, start = panel.states[:count], 1, time.time()
    print(json.dumps(panel.evaluate(policy, config, 'cpu', 'blind', (1., 1., .1), statistics, batch=min(32, 16))), f'{time.time() - start:.0f} s for {count}', flush=True)
print('weights untouched', all(torch.equal(before[name], value) for name, value in policy.named_parameters() if name in before), '| training mode', policy.training)
