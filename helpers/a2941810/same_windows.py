"""The same turned and push windows with the same noise for several weights: does the training error of 'turn' and 'push' really rise, or are the windows drawn harder? No gradients, some GB on the GPU beside the training. usage: same_windows.py NAME=WEIGHTS ... (below outputs)      DRAWS=6"""
import json
import os
import sys

import numpy as np
import torch

from rl_mix import Mix
from rl_sft import ROOT, load_entity_checkpoint, number, say
import so101.train_entity_sim as trainer

norm = json.loads((ROOT / 'outputs/night-2/weights-1006-mean/metadata.json').read_text())['normalization']
mix = Mix(norm, 5, 0)
batches = [(kind, batch) for _ in range(number('DRAWS', 6)) for kind, some in (('turn', [b for _, b in mix.turned()]), ('push', [mix.pushes()])) for batch in some]
say(len(batches), 'batches', {k: sum(len(b['images']) for kind, b in batches if kind == k) for k in ('turn', 'push')})
torch.mps.set_per_process_memory_fraction(10e9 / torch.mps.recommended_max_memory())
for word in sys.argv[1:]:
    name, weights = word.split('=')
    policy, config, _ = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.float().eval()
    found = {'turn': [], 'push': []}
    with torch.no_grad():
        for i, (kind, batch) in enumerate(batches):
            torch.manual_seed(1000 + i)
            torch.mps.manual_seed(1000 + i)
            losses = trainer.supervised_batch_losses(policy, dict(batch), config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, depth=(.02, .8))[0]
            found[kind].append(float(losses['action_loss']))
    say(name, {k: (round(float(np.mean(v)), 4), np.round(v, 3).tolist()) for k, v in found.items()})
    del policy
    torch.mps.empty_cache()
