"""How hard does each loss pull on the action part? Gradient norms of action, box, depth (as before, and with beta .02) and visibility into the action expert, on held-out windows, as in training (noised true future, box_to_base .78).
usage: grad_shares.py cpu|mps WEIGHTS BATCHES"""
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-mask/src']
import numpy as np
import torch
from torch.utils.data import default_collate

from so101 import train_entity_sim as t
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

W, ROOT, device = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), sys.argv[1]
kept = pickle.loads((W / 'score/rendered.pkl').read_bytes())
policy, config, _ = load_entity_checkpoint(ROOT / 'outputs' / sys.argv[2], device)
policy.float().train()
model = policy.model
model.box_to_base = .78
BASE = ('vlm_with_expert.lm_expert', 'action_in_proj', 'action_out_proj', 'action_time_mlp')
base = [p for n, p in model.named_parameters() if n.startswith(BASE) and p.requires_grad]
print(sum(p.numel() for p in base) // 10 ** 6, 'M weights in the action part')
held, real = {}, t.supervised_loss_terms


def keep(outputs, *rest, **options):
    held.update(outputs=outputs, rest=rest)
    return real(outputs, *rest, **options)


t.supervised_loss_terms = keep
order = np.random.default_rng(0).permutation(len(kept['cache']))
names = ('action', 'box', 'depth, beta 1', 'depth, beta .02', 'visibility')
total, single, logs, with_action = {n: None for n in names}, {n: [] for n in names}, [], {n: [] for n in names}
for b in range(int(sys.argv[3])):
    samples, _ = zip(*[kept['cache'][i] for i in order[8 * b:8 * b + 8]])
    torch.manual_seed(b)
    batch = default_collate(list(samples))
    if batch['images'].dtype == torch.uint8:
        batch['images'] = batch['images'].float().div_(255)
    losses = t.supervised_batch_losses(policy, batch, config, device, 'blind', False, 1., 1., 1., .1, micro_batch_size=8)[0]
    sharp = real(held['outputs'], *held['rest'], depth=(.02, 1.))['depth_loss']
    terms = {'action': losses['action_loss'] + losses['padding_loss'], 'box': losses['box_loss'], 'depth, beta 1': losses['depth_loss'], 'depth, beta .02': sharp, 'visibility': .1 * losses['visibility_loss']}
    logs.append([float(terms[n].detach()) for n in names])
    grads = {}
    for i, n in enumerate(names):
        found = torch.autograd.grad(terms[n], base, retain_graph=i < len(names) - 1, allow_unused=True)
        grads[n] = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten().float().cpu() for g, p in zip(found, base)])
        single[n].append(float(grads[n].norm()))
        total[n] = grads[n] if total[n] is None else total[n] + grads[n]
    for n in names:
        with_action[n].append(float(grads[n] @ grads['action'] / (grads[n].norm() * grads['action'].norm() + 1e-12)))
    print(time.strftime('%T'), b, {n: round(v[-1], 3) for n, v in single.items()}, flush=True)
logs = np.array(logs)
for i, n in enumerate(names):
    print(f"{n:16} loss {logs[:, i].mean():.4f} | gradient of 8 windows, share of action's {np.mean(np.array(single[n]) / single['action']):.2f} (from {np.min(np.array(single[n]) / single['action']):.2f} to {np.max(np.array(single[n]) / single['action']):.2f}) | "
          f"of all {8 * len(logs)} together {float(total[n].norm() / total['action'].norm()):.2f} | same direction as action, cosine {np.mean(with_action[n]):+.2f}")
rest = total['box'] + total['depth, beta .02'] + total['visibility']
print('box + depth .02 + visibility together', round(float(rest.norm() / total['action'].norm()), 2), '| as before', round(float((total['box'] + total['depth, beta 1'] + total['visibility']).norm() / total['action'].norm()), 2))
