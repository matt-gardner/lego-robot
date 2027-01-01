"""Run G's gradients for the same 8 windows, weights and noise, CPU against GPU, with everything it trains: depth, mask, box, image parts. usage: g_grad.py"""
from dataclasses import replace
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-mask/src']
import torch
from torch.utils.data import default_collate

from so101.control_model import modeling_entity_smolvla as m
from so101.control_model.image_parts import open_image_parts
from so101.control_model.mask_head import attach_mask_head
from so101.train_entity_sim import supervised_batch_losses

ROOT, N = Path(os.environ['LEGO_ROOT']), 8
torch.set_num_threads(8)
torch.mps.set_per_process_memory_fraction(26e9 / torch.mps.recommended_max_memory())
rows = pickle.loads((ROOT / 'outputs/scratch-a2941810/mask-train.pkl').read_bytes())
sets = {'first 8': rows[:8]}
found = {}
for device in ('mps', 'cpu'):
    policy, config, _ = m.load_entity_checkpoint(ROOT / 'outputs/entity-sft-corrections-2-same-model/training', device)
    policy.train()
    if device == 'cpu':
        policy.float()  # Half precision is very slow on the CPU; the comparison then includes its rounding.
    policy.model.vlm_with_expert.lm_expert.float()
    policy.model.box_to_base = .78
    open_image_parts(policy.model, 4)
    config = replace(config, image_layers=4)
    torch.manual_seed(5)
    attach_mask_head(policy)
    drawn = torch.Generator().manual_seed(11)
    policy.model.sample_noise = lambda shape, where: torch.randn(shape, generator=drawn).to(where)
    policy.model.sample_time = lambda count, where: (torch.rand(count, generator=drawn) * .999 + .001).to(where)
    for name, part in sets.items():
        batch = default_collate([s for _, _, s in part])
        batch['images'] = batch['images'].float().div_(255)
        losses = supervised_batch_losses(policy, batch, config, device, 'blind', False, 1., 1., 1., .1, micro_batch_size=N, window_seeds=list(range(7, 7 + N)), depth=(.02, .8, 1.))
        sum(row['loss'] for row in losses).div(N).backward()
        found[device, name] = {n: p.grad.detach().float().cpu().clone() for n, p in policy.named_parameters() if p.grad is not None}, {k: sum(float(r[k]) for r in losses) / N for k in losses[0]}
        policy.zero_grad(set_to_none=True)
    print(time.strftime('%T'), device, 'done', f'{torch.mps.driver_allocated_memory() / 1e9:.1f} GB' if device == 'mps' else '', flush=True)
    del policy, losses
    torch.mps.empty_cache()


def group(name):
    return next((g for g in ('mask_head', 'connector', 'vision_model', 'lm_expert', 'tracking_head') if g in name), 'other')


for name in sets:
    (a, la), (b, lb) = found['cpu', name], found['mps', name]
    assert a.keys() == b.keys()
    print(name, 'loss cpu', {k: round(v, 4) for k, v in la.items()}, 'gpu', {k: round(v, 4) for k, v in lb.items()})
    for g in ('mask_head', 'connector', 'vision_model', 'lm_expert', 'tracking_head', 'other'):
        own = [n for n in a if group(n) == g]
        x, y = torch.cat([a[n].flatten() for n in own]), torch.cat([b[n].flatten() for n in own])
        each = {n: float((a[n] * b[n]).sum() / (a[n].norm() * b[n].norm() + 1e-12)) for n in own}
        low = min(each, key=each.get)
        print(f'   {g:14} {len(own):4} arrays | cpu {float(x.norm()):9.4f} gpu {float(y.norm()):9.4f} | same direction {float(x @ y / (x.norm() * y.norm())):+.4f} | arrays above .95: {sum(v > .95 for v in each.values())} | lowest {each[low]:+.3f} {low[-60:]} {float(a[low].norm()):.4f}')
