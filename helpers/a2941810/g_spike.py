"""Which groups of 8 windows give a huge gradient, in which arrays, and is it the same when computed again? GPU. usage: g_spike.py GROUPS"""
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-mask/src']
import numpy as np
import torch
from torch.utils.data import default_collate

from so101 import train_entity_sim as t
from so101.control_model.image_parts import open_image_parts
from so101.control_model.mask_head import attach_mask_head
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

ROOT, D = Path(os.environ['LEGO_ROOT']), 'mps'
OUT = ROOT / 'outputs/scratch-a2941810'
torch.mps.set_per_process_memory_fraction(20e9 / torch.mps.recommended_max_memory())
train, held = (pickle.loads((OUT / f'mask-{name}.pkl').read_bytes()) for name in ('train', 'held'))
policy, config, _ = load_entity_checkpoint(ROOT / 'outputs/entity-sft-corrections-2-same-model/training', D)
policy.train()
model = policy.model
model.vlm_with_expert.lm_expert.float()
model.box_to_base = .78
images = open_image_parts(model, 4)
torch.manual_seed(0)
attach_mask_head(policy).load_state_dict(torch.load(OUT / 'mask-head-fitted.pt'))
action = {n: p for n, p in policy.named_parameters() if p.requires_grad and any(k in n for k in ('lm_expert', 'action_in_proj', 'action_out_proj', 'action_time_mlp'))}
order = np.random.default_rng(3).permutation(len(train))


def sizes(b, share):
    model.mask_to_base = share
    torch.manual_seed(b)
    rows = [train[i] for i in order[8 * b:8 * b + 8]] if b % 2 else [held[i] for i in np.random.default_rng(b).choice(len(held), 8, replace=False)]
    batch = default_collate([s for _, _, s in rows])
    batch['images'] = batch['images'].float().div_(255)
    policy.zero_grad(set_to_none=True)
    losses = t.supervised_batch_losses(policy, batch, config, D, 'blind', False, 1., 1., 1., .1, micro_batch_size=8, depth=(.02, .8, 1.))[0]
    losses['loss'].backward()
    size = lambda own: {n: float(p.grad.norm()) for n, p in own.items() if p.grad is not None}
    a, i = size(action), size(images)
    total = lambda s: sum(v * v for v in s.values()) ** .5
    return total(a), total(i), max(i, key=i.get), max(i.values()), {k: round(float(v.detach()), 3) for k, v in losses.items()}


for share in (0., .05):
    for b in range(int(sys.argv[1])):
        a, i, name, most, losses = sizes(b, share)
        print(f'mask share {share} group {b:2} | action part {a:8.3f} | image parts {i:10.3f} | most in {name[-52:]} {most:.3f} | {losses if share == 0 else ""}', flush=True)
        if i > 30:
            print('      again', [round(x, 3) for x in sizes(b, share)[:2]])
