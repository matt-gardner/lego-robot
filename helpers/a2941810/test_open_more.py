"""All 12 layers of the image encoder opened from a 4-layer checkpoint: same features, a gradient in every tensor, the same on the Mac's GPU as on the CPU, small steps count, and what is saved is read back to the bit. Encoder and connector alone, on 2 pictures.
usage: test_open_more.py WEIGHTS [cpu|mps]"""
import copy
import dataclasses
import os
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np
import torch

from rl_sft import ROOT, W, load_entity_checkpoint, open_encoder, save_entity_checkpoint

weights, gpu = sys.argv[1], sys.argv[2:] == ['mps']
policy, config, norm = load_entity_checkpoint(ROOT / 'outputs' / weights, 'cpu')
policy.float().eval()
for p in policy.parameters():
    p.requires_grad_(False)
whole = policy.model.vlm_with_expert
rows = pickle.loads((W / 'push-panel.pkl').read_bytes())
pictures = torch.stack([torch.as_tensor(np.asarray(rows[i]['sample']['images'])[0]) for i in (0, 7)]).float() / 255
pictures = torch.nn.functional.interpolate(pictures, (384, 512), mode='bilinear')
pictures = torch.nn.functional.pad(pictures, (0, 0, 128, 0)) * 2 - 1
with torch.no_grad():
    before = whole.embed_image(pictures)
four = {k: v.clone() for k, v in open_encoder(policy, 4).items()}
own = open_encoder(policy, 12)
config = dataclasses.replace(config, image_layers=policy.model.open_image_layers)
print('open now', policy.model.open_image_layers, 'layers,', len(own), 'tensors,', round(sum(p.numel() for p in own.values()) / 1e6, 1), 'M numbers; with 4:', len(four), round(sum(p.numel() for p in four.values()) / 1e6, 1), 'M')
with torch.no_grad():
    assert torch.equal(before, whole.embed_image(pictures)), 'opening changed the features'
aim = torch.randn(before.shape, generator=torch.Generator().manual_seed(1))


def gradients(model, device):
    names = open_encoder_names(model)
    for p in names.values():
        p.grad = None
    (model.embed_image(pictures.to(device)).float() * aim.to(device)).mean().backward()
    return {k: p.grad.detach().float().cpu().clone() for k, p in names.items()}


def open_encoder_names(model):
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


on_cpu = gradients(whole, 'cpu')
assert len(on_cpu) == len(own) and all(g.abs().max() > 0 and torch.isfinite(g).all() for g in on_cpu.values()), 'a tensor without a gradient'
print('CPU: a gradient in all', len(on_cpu), 'tensors; size by layer', {k.split('encoder.layers.')[1].split('.')[0]: 0 for k in on_cpu if 'encoder.layers.' in k}.keys())
if gpu:
    whole.get_vlm_model().vision_model.to('mps'), whole.get_vlm_model().connector.to('mps')
    for run in range(3):
        there = gradients(whole, 'mps')
        off = {k: float((there[k] - g).norm() / g.norm()) for k, g in on_cpu.items()}
        scale = float(np.median([float(g.norm()) for g in on_cpu.values()]))
        noise = {k: float(on_cpu[k].norm()) / scale for k in off if k.endswith('k_proj.bias')}  # A constant added to all keys cancels in the attention: their true gradient is 0, what there is is rounding.
        off = {k: v for k, v in off.items() if k not in noise}
        worst = max(off, key=off.get)
        print(f'   key biases (true gradient 0): size at most {max(noise.values()):.1e} of the middle tensor')
        assert max(noise.values()) < 1e-3 and all(float(there[k].norm()) / scale < 1e-3 for k in noise)
        print(f'GPU run {run}: largest difference from the CPU {off[worst]:.2%} in {worst.split("get_vlm")[-1]}, middle {np.median(list(off.values())):.3%}; first open norm', {k.split('.')[-2] + '.' + k.split('.')[-1]: round(v, 5) for k, v in off.items() if 'layers.0.layer_norm1' in k})
        assert off[worst] < .05, 'the gradient on the GPU is another'
    print('graphics GB', round(torch.mps.driver_allocated_memory() / 1e9, 2))
    whole.get_vlm_model().vision_model.to('cpu'), whole.get_vlm_model().connector.to('cpu')
first = {k: p.detach().clone() for k, p in own.items()}
optimizer = torch.optim.AdamW(list(own.values()), lr=1e-6, weight_decay=0.)  # A tenth of the planned rate; half precision would lose it.
gradients(whole, 'cpu')
optimizer.step()
assert all(not torch.equal(first[k], p) for k, p in own.items()), 'a small step was lost'
with torch.no_grad():
    after = whole.embed_image(pictures)
folder = W / 'open-more-test'
source = __import__('json').loads((ROOT / 'outputs' / weights / 'metadata.json').read_text())['source_checkpoint']
save_entity_checkpoint(folder, policy, config, source, norm, exist_ok=True)
kept = {k: p.detach().clone() for k, p in own.items()}
del policy, whole, optimizer
again, read, _ = load_entity_checkpoint(folder, 'cpu')
assert read.image_layers == 12 and again.model.open_image_layers == 12
found = dict(again.named_parameters())
assert all(torch.equal(found[k], v) and found[k].dtype == torch.float32 for k, v in kept.items()), 'not read back to the bit'
again.float().eval()
with torch.no_grad():
    assert torch.equal(after, again.model.vlm_with_expert.embed_image(pictures))
shutil.rmtree(folder)
print('ALL RIGHT: same features, every layer learns, read back to the bit with image_layers', read.image_layers)
