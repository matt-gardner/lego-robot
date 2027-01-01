"""Where each loss of the running loop sends its gradient (262ce8a1, Jan 1): one loss at a time, set up as loop.py does it, weights of step 720 (mean), 16 held-back windows. Nothing is changed or saved. usage: loss_reach.py [WEIGHTS]"""
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from rl_sft import ROOT, attach_mask_head, load_entity_checkpoint, number, open_encoder
import so101.train_entity_sim as trainer

W = Path(__file__).parent


def main():
    weights, began = sys.argv[1] if len(sys.argv) > 1 else 'loop-1-fork-390/weights-720-mean', time.time()
    torch.mps.set_per_process_memory_fraction(14e9 / torch.mps.recommended_max_memory())
    policy, config, _ = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.float().eval()
    m = policy.model
    for p in m.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    learns.update(open_encoder(policy, number('IMAGE_LAYERS', 4)))
    m.rl_train_full_model = True
    attach_mask_head(policy, torch.load(ROOT / 'outputs' / weights / 'mask_head.pt', map_location='cpu', weights_only=True))
    learns.update({k: p for k, p in policy.named_parameters() if 'mask_head' in k})
    print('image layers open', number('IMAGE_LAYERS', 4), '| tensors', len(learns))

    def group(name):
        return next((title for title, parts in (('mask head', ('mask_head',)), ('tracking head', ('tracking_head', 'entity_to_expert')), ('connector', ('connector',)), ('image encoder', ('vision_model',)), ('action expert', ('lm_expert',))) if any(x in name for x in parts)), 'other inputs/outputs')

    rows = pickle.loads((W / 'held-sets-1.pkl').read_bytes())
    some = [rows[i]['sample'] for i in np.random.default_rng(0).choice(len(rows), 16, replace=False)]
    batch = default_collate([{k: torch.as_tensor(v) if isinstance(v, np.ndarray) else v for k, v in s.items()} for s in some])
    batch['images'] = batch['images'].float().div_(255) if batch['images'].dtype == torch.uint8 else batch['images'].float()
    titles = 'tracking head', 'action expert', 'connector', 'image encoder', 'mask head', 'other inputs/outputs'

    def one(name, weight, box=.78, base=.5, images=.25):
        """The gradient of one loss alone, times its weight in the loop, over 4 parts of 4 windows."""
        m.box_to_base, m.mask_to_base, m.mask_to_images = box, base, images
        policy.zero_grad(set_to_none=True)
        value = 0.
        for low in range(0, 16, 4):
            piece = {k: v[low:low + 4] if isinstance(v, torch.Tensor) else [list(c)[low:low + 4] for c in v] if k == 'roles' else list(v)[low:low + 4] for k, v in batch.items()}
            losses = trainer.supervised_batch_losses(policy, piece, config, 'mps', 'blind', False, 1., 1., 1., .1, window_seeds=list(range(low, low + 4)), depth=(.02, .8, 1., 1.))[0]
            (weight * losses[name] / 4).backward()
            value += float(losses[name].detach()) / 4
            del losses
        found = {k: p.grad.detach().float().cpu() for k, p in learns.items() if p.grad is not None}
        norms = {t: float(torch.sqrt(sum((g ** 2).sum() for k, g in found.items() if group(k) == t))) if any(group(k) == t for k in found) else None for t in titles}
        print(f"{name:13} x{weight} box_to_base {box} mask {base}/{images} | loss {value:.3f} | " + ' | '.join(f"{t} {'none' if norms[t] is None else format(norms[t], '.4f')}" for t in titles), flush=True)
        return found

    action = one('action_loss', 1.)
    for name, weight in (('depth_loss', .8), ('box_loss', 1.), ('mask_loss', 1.)):
        own = one(name, weight)
        for t in ('action expert', 'image encoder', 'connector'):
            keys = [k for k in own if k in action and group(k) == t]
            if keys:
                x, y = (torch.cat([g[k].flatten() for k in keys]) for g in (own, action))
                print(f'     {t}: direction against the action loss {float(x @ y / (x.norm() * y.norm() + 1e-12)):+.3f}, size {float(x.norm() / y.norm()):.2f} of it')
    print('CONTROL, cut off as in the class default:')
    one('depth_loss', .8, box=0.)
    one('box_loss', 1., box=0.)
    one('mask_loss', 1., base=0., images=0.)
    print(f'{time.time() - began:.0f} s, graphics {torch.mps.driver_allocated_memory() / 1e9:.1f} GB')


if __name__ == '__main__':
    main()
