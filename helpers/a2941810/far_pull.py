"""How hard does the mask pull on the action part from G's weights, with every picture counting the same and with far ones three times? CPU, real backward passes. usage: far_pull.py GROUPS"""
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = [__import__('os').environ['CODES'] + '/code-mask/src']
import numpy as np
import torch
from torch.utils.data import default_collate

from so101 import train_entity_sim as t
from so101.control_model.mask_head import attach_mask_head, picture_weights
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

ROOT = Path(os.environ['LEGO_ROOT'])
OUT, G = ROOT / 'outputs/scratch-a2941810', ROOT / 'outputs/depth-mask-image/training'
torch.set_num_threads(4)
rows = {n: pickle.loads((OUT / f'mask-{n}.pkl').read_bytes()) for n in ('held', 'train')}
policy, config, _ = load_entity_checkpoint(G, 'cpu')
head = torch.load(G / 'mask_head.pt', map_location='cpu')
if len(sys.argv) > 2:  # A running run's last save, FOLDER below outputs: its weights in place of G's.
    os.link(ROOT / 'outputs' / sys.argv[2] / 'training/training_state.pt', OUT / 'pull-state.pt')  # Stays readable while the run writes the next one.
    try:
        state = torch.load(OUT / 'pull-state.pt', map_location='cpu', weights_only=False)
    finally:
        (OUT / 'pull-state.pt').unlink()
    own = dict(policy.named_parameters())
    with torch.no_grad():
        for name, value in {**state['model'], **state['image_parts']['model']}.items():
            own[name].copy_(value)
    head = state['mask_head']['model']
    print('weights of step', state['step'], 'share now', state['log']['steps'][-1].get('mask_to_base'))
attach_mask_head(policy, head)
policy.float().train()
model = policy.model
model.box_to_base, model.mask_to_base = .78, 1.
action = [p for n, p in model.named_parameters() if n.startswith(('vlm_with_expert.lm_expert', 'action_in_proj', 'action_out_proj', 'action_time_mlp')) and p.requires_grad]
keep, real = {}, t.supervised_loss_terms


def hold(outputs, *rest, **options):
    keep.update(outputs=outputs, rest=rest)
    return real(outputs, *rest, **options)


t.supervised_loss_terms = hold
total, single = {}, {}
for b in range(int(sys.argv[1])):
    own = rows['train' if b % 3 else 'held']  # Most windows of a run are training ones; the first of three is of other piles.
    batch = default_collate([own[i][2] for i in np.random.default_rng(b).choice(len(own), 8, replace=False)])
    batch['images'] = batch['images'].float().div_(255)
    torch.manual_seed(b)
    losses = t.supervised_batch_losses(policy, batch, config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, depth=(.02, .8, 1.))[0]
    terms = {'action': losses['action_loss'] + losses['padding_loss'], 'depth': .8 * losses['depth_loss'], 'mask': losses['mask_loss'], 'mask, far 3': real(keep['outputs'], *keep['rest'], depth=(.02, .8, 1., 3.))['mask_loss']}
    for i, (name, value) in enumerate(terms.items()):
        policy.zero_grad(set_to_none=True)
        value.backward(retain_graph=i < len(terms) - 1)
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in action])
        single.setdefault(name, []).append(float(g.norm()))
        total[name] = total[name] + g if name in total else g.clone()
    print(time.strftime('%T'), b, 'far', int((picture_weights(batch['target_mask'], 3.) > 1).sum()), {n: round(v[-1], 3) for n, v in single.items()}, {n: round(float(v.detach()), 3) for n, v in terms.items()}, flush=True)
size = lambda g: float(g.double().square().sum()) ** .5
for n in total:
    print(f"{n:12} of 8 windows, middle {np.median(np.array(single[n]) / single['action']):.2f}, mean {np.mean(np.array(single[n]) / single['action']):.2f} | all together {size(total[n]) / size(total['action']):.2f}")
for share in (.08, .2, .3, .4, .5):
    print('share', share, 'depth and mask together', {n: round(size(total['depth'] + share * total[n]) / size(total['action']), 2) for n in ('mask', 'mask, far 3')})
