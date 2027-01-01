"""PyTorch 2.11 on the GPU: a LayerNorm whose INPUT needs no gradient gets a wrong gradient for its own weights (found Jan 1 with the mask head). Which trained ones of the running model are such, set up as loop.py does it? One window, forward only, CPU. And the bare fault, smallest case. usage: norm_fault.py"""
import os
from pathlib import Path
import pickle

import numpy as np
import torch
from torch import nn
from torch.utils.data import default_collate

W = Path(__file__).parent
torch.set_num_threads(4)


def bare():
    torch.manual_seed(0)
    for shape in ((4, 50, 64), (4, 1024, 768)):
        x, aim = torch.randn(*shape), torch.randn(*shape)
        for kind in (nn.LayerNorm, nn.Linear, nn.GroupNorm):
            right = None
            for device, wants in (('cpu', False), ('mps', True), ('mps', False)):
                torch.manual_seed(1)
                m = (kind(shape[2]) if kind is nn.LayerNorm else kind(shape[2], shape[2]) if kind is nn.Linear else kind(2, shape[1])).to(device)
                ((m(x.to(device).detach().requires_grad_(wants)) - aim.to(device)) ** 2).mean().backward()
                g = m.weight.grad.cpu()
                right = g if right is None else right
                print(shape, kind.__name__, device, 'input wants a gradient' if wants else 'input wants none', f'difference from CPU {float((g - right).norm() / right.norm()):.5f}')


def main():
    bare()
    torch.backends.mps.is_available = lambda: False
    from rl_sft import ROOT, attach_mask_head, load_entity_checkpoint, open_encoder
    import so101.train_entity_sim as trainer
    policy, config, _ = load_entity_checkpoint(ROOT / 'outputs/loop-1-fork-390/weights-720-mean', 'cpu')
    policy.float().eval()
    m = policy.model
    m.box_to_base = .78
    for p in m.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    learns.update(open_encoder(policy, 12))
    m.rl_train_full_model = True
    attach_mask_head(policy, torch.load(ROOT / 'outputs/loop-1-fork-390/weights-720-mean/mask_head.pt', map_location='cpu', weights_only=True))
    m.mask_to_base, m.mask_to_images = .5, .25
    ids, seen = {id(p): k for k, p in policy.named_parameters() if p.requires_grad}, {}
    own = nn.functional.layer_norm

    def watched(x, shape, weight=None, bias=None, eps=1e-5):
        if weight is not None and torch.is_grad_enabled():
            name = ids.get(id(weight), 'a frozen one')
            seen.setdefault(name, []).append(bool(x.requires_grad))
        return own(x, shape, weight, bias, eps)
    nn.functional.layer_norm = torch.nn.modules.normalization.F.layer_norm = watched
    row = pickle.loads((W / 'held-sets-1.pkl').read_bytes())[0]['sample']
    batch = default_collate([{k: torch.as_tensor(v) if isinstance(v, np.ndarray) else v for k, v in row.items()}])
    batch['images'] = batch['images'].float().div_(255) if batch['images'].dtype == torch.uint8 else batch['images'].float()
    trainer.supervised_batch_losses(policy, batch, config, 'cpu', 'blind', False, 1., 1., 1., .1, window_seeds=[0], depth=(.02, .8, 1., 1.))
    print(len(seen), 'LayerNorms used; trained ones whose input wants NO gradient:')
    for name, wants in seen.items():
        if name != 'a frozen one' and not all(wants):
            print('  ', name, wants)
    print('trained tensors with norm in the name:', len([k for k in ids.values() if 'norm' in k]))


if __name__ == '__main__':
    main()
