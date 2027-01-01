"""Two tries of rl_sft.py's parts without a server: the worth of episodes on made-up groups, then one live SFT loss with the mask on the GPU (time, sizes of gradients). usage: rl_parts.py values | sft"""
import os
import sys
import time

import numpy as np
import torch

import rl_sft as m


class E:
    def __init__(self, success, took, rough):
        rng = np.random.default_rng(int(took * 10))
        self.success, self.outcome = success, dict(episode_s=took)
        self.decisions = [dict(time_s=i * .5, rows=15, targets=np.cumsum(rng.normal(size=(16, 6)) * rough, 0)) for i in range(4)]


if __name__ != '__main__':  # A render worker reads this file too.
    pass
elif sys.argv[1] == 'values':
    groups = [[E(True, 5, .01), E(True, 7, .01), E(False, 9, .01), E(False, 9, .01)], [E(True, 5, .01), E(True, 6, .01), E(True, 7, .01), E(True, 6, .03)], [E(False, 5, .01)] * 4, [E(None, 5, .01)] * 4]
    values, kinds = m.values_of(groups, .5)
    for v, k in zip(values, kinds):
        print(k, v.round(3), 'sum', v.sum().round(6))
else:
    policy, config, normalization = m.load_entity_checkpoint(m.ROOT / 'outputs' / os.environ['WEIGHTS'], 'mps')
    policy.float().eval()
    policy.model.box_to_base = .78
    for p in policy.model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {key: p for key, p in policy.named_parameters() if p.requires_grad}
    learns.update(m.open_encoder(policy, int(os.environ.get('IMAGE_LAYERS', 4))))
    print(len(learns), 'learn', flush=True)
    m.attach_mask_head(policy, torch.load(m.ROOT / 'outputs' / os.environ['HEAD'], map_location='cpu', weights_only=True))
    masks = m.MaskTraining(policy, 2e-4)
    policy.model.mask_to_images = .25
    began = time.time()
    sft = m.Sft(policy, config, normalization, masks, m.DATA / 'sft-audited-20261226', os.environ['CORRECTIONS'], 1)
    print('streams open after', round(time.time() - began), 's', flush=True)
    size = lambda: float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in learns.values() if p.grad is not None)))
    for to_base in (0., 1., 0., .5):
        for p in learns.values():
            p.grad = None
        policy.model.mask_to_base = to_base
        began = time.time()
        loss = float(sft.loss())
        print('mask_to_base', to_base, 'loss', round(loss, 3), 'gradient', round(size(), 3), sft.last, round(time.time() - began, 1), 's |', round(torch.mps.driver_allocated_memory() / 1e9, 1), 'GB', flush=True)
    # Is the gradient of the first layers right? Against the loss itself, moved a little along it. The same windows and noise both times.
    batch = sft.corrected()
    batch = {k: v[:8] if isinstance(v, torch.Tensor) else [x[:8] for x in v] if k == 'roles' else v[:8] for k, v in batch.items()}
    first = {key: p for key, p in learns.items() if 'vision_model' in key}

    def loss_of(grad):
        torch.manual_seed(5), torch.mps.manual_seed(5)
        with torch.set_grad_enabled(grad):
            if grad:
                return float(m.trainer.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, accumulate_gradients=True, depth=(.02, .8, 1., 1.))[0]['action_loss'])
            return float(m.trainer.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 0., 0., micro_batch_size=8, depth=(.02, 0., 0., 1.))[0]['action_loss'])
    policy.model.mask_to_base = policy.model.mask_to_images = 0.
    for part in ('layer_norm1', 'self_attn.q_proj', 'mlp.fc1', ''):
        some = {key: p for key, p in first.items() if part in key}
        for p in learns.values():
            p.grad = None
        torch.manual_seed(5), torch.mps.manual_seed(5)
        m.trainer.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 0., 0., micro_batch_size=8, accumulate_gradients=True, depth=(.02, 0., 0., 1.))
        norm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in some.values())))
        ways, step = {key: p.grad / norm for key, p in some.items()}, .02
        found = []
        for sign in (1, -2):
            with torch.no_grad():
                for key, p in some.items():
                    p.add_(ways[key], alpha=sign * step)
            found.append(loss_of(False))
        with torch.no_grad():
            for key, p in some.items():
                p.add_(ways[key], alpha=step)
        print('first layers', part or 'all', 'gradient', round(norm, 4), 'measured', round((found[0] - found[1]) / (2 * step), 4), flush=True)
    sft.close()
