"""Which part of night-3's newest weights raises the error on turned and push windows? The same windows as same_windows.py; one part at a time put back to the start's. usage: which_part.py START NOW (below outputs)      DRAWS=6"""
import json
import sys

import numpy as np
import torch

from rl_mix import Mix
from rl_sft import ROOT, load_entity_checkpoint, number, say
import so101.train_entity_sim as trainer

start, now = sys.argv[1:3]
norm = json.loads((ROOT / 'outputs' / start / 'metadata.json').read_text())['normalization']
mix = Mix(norm, 5, 0)
batches = [(kind, batch) for _ in range(number('DRAWS', 6)) for kind, some in (('turn', [b for _, b in mix.turned()]), ('push', [mix.pushes()])) for batch in some]
torch.mps.set_per_process_memory_fraction(10e9 / torch.mps.recommended_max_memory())
policy, config, _ = load_entity_checkpoint(ROOT / 'outputs' / now, 'mps')
policy.float().eval()
old, new = (torch.load(ROOT / 'outputs' / name / 'model.pt', map_location='cpu', weights_only=True) for name in (start, now))
own = dict(policy.named_parameters())
image = {k for k in own if 'vision_model' in k or 'connector' in k}
distance = {k for k in own if 'told_distance_proj' in k}
rest = {k for k in own if k in new and k not in image | distance and k in old}
for name, keys in (('image layers', image), ('the rest', rest)):
    moved = [float((new[k].float() - old[k].float()).norm() / old[k].float().norm().clamp(min=1e-9)) for k in keys if not torch.equal(new[k].float(), old[k].float())]
    say(name, len(moved), 'tensors moved, by a share of their size: median', round(float(np.median(moved)), 5), 'most', round(max(moved), 4))


def measure(name, back=()):
    with torch.no_grad():
        for k in back:
            own[k].copy_((old[k] if k in old else torch.zeros_like(new[k])).to(own[k]))
        found = {'turn': [], 'push': []}
        for i, (kind, batch) in enumerate(batches):
            torch.manual_seed(1000 + i)
            torch.mps.manual_seed(1000 + i)
            found[kind].append(float(trainer.supervised_batch_losses(policy, dict(batch), config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, depth=(.02, .8))[0]['action_loss']))
        for k in back:
            own[k].copy_(new[k].to(own[k]))
    say(name, {k: round(float(np.mean(v)), 4) for k, v in found.items()})


measure('as it is')
measure('distance off', distance)
measure('image layers as at the start', image)
measure('the rest as at the start', rest | distance)
