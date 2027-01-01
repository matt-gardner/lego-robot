"""With the real weights and real windows on the CPU: is the gradient in parts that of the whole batch, and which image parts are trained and reached by the corrections' loss?"""
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-turned/src']
import torch
from torch.utils.data import default_collate

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import supervised_batch_losses

W, ROOT, N = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), int(os.environ.get('N', 8))
torch.set_num_threads(4)
samples = pickle.loads((W / 'turned/panel.pkl').read_bytes()).samples[:N]
state = torch.load(ROOT / 'outputs/entity-sft-corrections-2-same-model/training/training_state.pt', map_location='cpu', weights_only=False, mmap=True)
policy, config, _ = load_entity_checkpoint(ROOT / 'outputs/entity-sft-corrections-2-same-model/training', 'cpu')
trained = set(state['model'])
names = dict(policy.named_parameters())
for name, p in names.items():
    p.requires_grad_(name in trained)
policy.float().train()
print('trained arrays', len(trained), 'of', len(names), '| numbers', round(sum(names[n].numel() for n in trained) / 1e6, 1), 'of', round(sum(p.numel() for p in names.values()) / 1e6, 1), 'million')
groups = {}
for name, p in names.items():
    part = ('image encoder' if 'vision_model' in name else 'image connector' if 'connector' in name else 'language model' if '.vlm.' in name else 'action expert' if 'lm_expert' in name else name.split('.')[1])
    g = groups.setdefault(part, [0, 0]); g[0] += p.numel(); g[1] += p.numel() * (name in trained)
for part, (all_, own) in sorted(groups.items(), key=lambda x: -x[1][0]):
    print(f'  {part:28} {all_ / 1e6:7.2f} million, trained {own / 1e6:7.2f}')


def gradient(micro, scale=1.):
    policy.zero_grad(set_to_none=True)
    policy.model.box_to_base = .78
    torch.manual_seed(5)
    batch = default_collate(samples)
    batch['images'] = batch['images'].float().div_(255)
    began = time.time()
    losses, _, _ = supervised_batch_losses(policy, batch, config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=micro, accumulate_gradients=micro < N, loss_scale=scale)
    if micro >= N:
        (scale * losses['loss']).backward()
    print('micro', micro, 'loss', round(float(losses['loss'].detach()), 6), round(time.time() - began), 's', flush=True)
    return {n: names[n].grad.clone() for n in trained if names[n].grad is not None}


whole = gradient(N, .5)
norm = lambda g, keys: float(sum((g[k].double() ** 2).sum() for k in keys) ** .5)
print('gradient reaches', len(whole), 'of', len(trained), 'trained arrays; not:', sorted(trained - whole.keys())[:5])
for part in ('vision_model', 'connector', 'lm_expert', 'entity_'):
    keys = [k for k in whole if part in k]
    print(f'  size of the gradient in {part}:', f'{norm(whole, keys):.4g}' if keys else 'no trained array')
for micro in (N // 2, N // 4):
    parts = gradient(micro, .5)
    print('micro', micro, 'relative difference of the gradient', f"{norm({k: parts[k] - whole[k] for k in whole}, whole) / norm(whole, whole):.2e}", flush=True)
