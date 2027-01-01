"""One micro-batch exactly as the trainer runs it, with the same noise on every device; the gradient of each trained array is kept. usage: CODE=<checkout> grad_one.py DEVICE OUT.pt    then: grad_one.py compare A.pt B.pt"""
from dataclasses import replace
import os
from pathlib import Path
import pickle
import sys
import time

import torch

if sys.argv[1] == 'compare':
    a, b = (torch.load(p) for p in sys.argv[2:4])
    print('loss', a['loss'], b['loss'])
    rows, groups = [], {}
    for n, x in a['gradient'].items():
        y = b['gradient'][n]
        same = float((x * y).sum() / (x.norm() * y.norm() + 1e-20))
        apart = float((x - y).norm() / (x.norm() + 1e-20))
        part = 'connector' if '.connector.' in n else 'encoder' if 'vision_model' in n else 'action and rest'
        groups.setdefault(part, []).append((apart, same, float(x.norm()), float(y.norm()), n))
        rows.append((apart, same, float(x.norm()), float(y.norm()), n))
    for part, own in groups.items():
        print(f'{part:16} {len(own)} arrays | same direction above 0.99: {sum(r[1] > .99 for r in own)} | size {sum(r[2] ** 2 for r in own) ** .5:.3f} {sum(r[3] ** 2 for r in own) ** .5:.3f}')
    whole = sum(r[2] ** 2 for r in rows) ** .5
    for r in sorted((r for r in rows if r[2] > 1e-6 * whole or r[3] > 1e-6 * whole), key=lambda r: r[1])[:8]:
        print(f'   {r[4].replace("model.vlm_with_expert.", "")[:86]:86} apart {r[0]:9.3f} same direction {r[1]:+.4f} sizes {r[2]:.4f} {r[3]:.4f}')
    raise SystemExit
sys.path[:0] = [os.environ['CODE'] + '/src']
from torch.utils.data import default_collate

from so101.control_model import modeling_entity_smolvla as m
from so101.control_model.image_parts import open_image_parts
from so101.train_entity_sim import supervised_batch_losses

W, ROOT, N, device = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), int(os.environ.get('N', 8)), sys.argv[1]
torch.set_num_threads(8)
if device == 'mps':
    torch.mps.set_per_process_memory_fraction(12e9 / torch.mps.recommended_max_memory())
policy, config, _ = m.load_entity_checkpoint(ROOT / 'outputs/entity-sft-corrections-2-same-model/training', device)
policy.train()
policy.model.vlm_with_expert.lm_expert.float()
policy.model.box_to_base = .78
open_image_parts(policy.model, 4)
config = replace(config, image_layers=4)
draw = torch.Generator().manual_seed(3)
policy.model.sample_noise = lambda shape, where: torch.randn(shape, generator=draw).to(where)
policy.model.sample_time = lambda count, where: (torch.rand(count, generator=draw) * .9 + .05).to(where)
batch = default_collate(pickle.loads((W / 'panels/training.pkl').read_bytes()).samples[:N])
batch['images'] = batch['images'].float() / 255
began = time.time()
losses, *_ = supervised_batch_losses(policy, batch, config, device, 'blind', False, 1., 1., 1., .1, micro_batch_size=N, accumulate_gradients=True)
torch.save(dict(loss=float(losses['loss']), gradient={n: p.grad.detach().float().cpu() for n, p in policy.named_parameters() if p.grad is not None}), sys.argv[2])
print(time.strftime('%T'), device, os.environ['CODE'], f'{time.time() - began:.0f} s, loss {float(losses["loss"]):.4f}')
