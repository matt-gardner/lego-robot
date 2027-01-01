"""The gradient of the image parts for the same windows and weights, CPU against GPU, array by array. usage: grad_device.py [LAYERS]"""
from dataclasses import replace
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import torch
from torch.utils.data import default_collate

from so101.control_model import modeling_entity_smolvla as m
from so101.control_model.image_parts import image_parts, open_image_parts
from so101.train_entity_sim import supervised_batch_losses

W, ROOT, N, LAYERS = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 2, int(sys.argv[1]) if len(sys.argv) > 1 else 4
torch.set_num_threads(6)
torch.mps.set_per_process_memory_fraction(6e9 / torch.mps.recommended_max_memory())
K = ROOT / 'outputs/entity-sft-corrections-2-same-model/training'
sets = {'corrections': pickle.loads((W / 'panels/training.pkl').read_bytes()).samples[:N], 'ordinary': [s for s, _ in pickle.loads((W / 'score/rendered.pkl').read_bytes())['cache'][:N]]}
found = {}
for device in ('mps', 'cpu'):
    policy, config, _ = m.load_entity_checkpoint(K, device)
    policy.train()
    policy.model.vlm_with_expert.lm_expert.float()
    policy.model.box_to_base = .78
    open_image_parts(policy.model, LAYERS)
    config = replace(config, image_layers=LAYERS)
    own = image_parts(policy.model, LAYERS)
    expert = {n: p for n, p in policy.named_parameters() if p.requires_grad and n not in own}
    for name, samples in sets.items():
        batch = default_collate(samples)
        batch['images'] = batch['images'].float()
        if batch['images'].max() > 1.5:
            batch['images'] /= 255
        noise = [7 + i for i in range(N)]
        losses = supervised_batch_losses(policy, batch, config, device, 'blind', False, 1., 1., 1., .1, micro_batch_size=N, window_seeds=noise)  # The same noise on both.
        sum(row['loss'] for row in losses).div(N).backward()
        found[device, name] = ({n: p.grad.detach().float().cpu().clone() for n, p in own.items()}, float(sum(row['loss'] for row in losses)) / N,
                               sum(float(p.grad.float().square().sum()) for p in expert.values() if p.grad is not None) ** .5)
        policy.zero_grad(set_to_none=True)
    del policy
    torch.mps.empty_cache()
    print(time.strftime('%T'), device, 'done', flush=True)
    if device == 'mps':
        a, b = (found['mps', name][0] for name in sets)
        for n in sorted(a, key=lambda n: -float(a[n].norm()))[:8]:
            print(f'   {n.replace("model.vlm_with_expert.vlm.model.", ""):75} {tuple(a[n].shape)} two batches: {float(a[n].norm()):8.3f} {float(b[n].norm()):8.3f} same direction {float((a[n] * b[n]).sum() / (a[n].norm() * b[n].norm() + 1e-12)):+.3f}', flush=True)
for name in sets:
    (a, loss_a, rest_a), (b, loss_b, rest_b) = found['cpu', name], found['mps', name]
    size = lambda g, part: sum(float(v.square().sum()) for n, v in g.items() if part in n) ** .5
    print(f'{name}: loss cpu {loss_a:.4f} gpu {loss_b:.4f} | other weights cpu {rest_a:.3f} gpu {rest_b:.3f} | connector {size(a, "connector"):.3f} {size(b, "connector"):.3f} | encoder {size(a, "vision_model"):.3f} {size(b, "vision_model"):.3f}')
    rows = sorted(a, key=lambda n: -float((a[n] - b[n]).norm()))
    for n in rows[:14]:
        cosine = float((a[n] * b[n]).sum() / (a[n].norm() * b[n].norm() + 1e-12))
        print(f'   {n.replace("model.vlm_with_expert.vlm.model.", ""):75} cpu {float(a[n].norm()):8.3f} gpu {float(b[n].norm()):8.3f} same direction {cosine:+.3f}')
    good = [float((a[n] * b[n]).sum() / (a[n].norm() * b[n].norm() + 1e-12)) for n in a]
    print('   arrays with the same direction above 0.95:', sum(x > .95 for x in good), 'of', len(good))
print({n: (tuple(x.shape)) for x, n in list({id(s['images']): (s['images'], i) for i, s in enumerate(sets['corrections'])}.values())[:1]})
