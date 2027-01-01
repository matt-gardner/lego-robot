"""Is the mask head's own gradient right on the GPU, with and without a gradient passed on to its inputs (Jan 1)? Head alone, saved weights, made-up features of the real shapes: CPU against GPU. usage: mask_head_grad.py"""
import os
from pathlib import Path

import torch

from so101.control_model.mask_head import MaskHead, mask_losses, mask_target

ROOT = Path(os.environ['LEGO_ROOT']) / 'outputs/loop-1-fork-390/weights-720-mean/mask_head.pt'
torch.set_num_threads(4)


def main():
    weights = torch.load(ROOT, map_location='cpu', weights_only=True)
    sizes = [weights[f'{k}.0.weight'].shape[0] for k in ('of_patch', 'of_token', 'of_action')]
    torch.manual_seed(0)
    tokens = 64
    made = torch.randn(4, 1024, sizes[0]), torch.randn(4, tokens, sizes[1]), torch.randn(4, 50, sizes[2])
    shown = torch.zeros(4, 240, 320, dtype=torch.bool)
    shown[:, 90:150, 120:190] = True
    found = {}
    for device in ('cpu', 'mps'):
        for passed in (False, True):
            head = MaskHead(*sizes, goal='goal_question' in weights).to(device)
            head.load_state_dict(weights)
            given = [x.to(device).detach().requires_grad_(passed) for x in made]
            loss = mask_losses(head(*given), mask_target(shown.to(device))).mean()
            loss.backward()
            found[device, passed] = {k: p.grad.float().cpu() for k, p in head.named_parameters() if p.grad is not None}
            print(device, 'inputs want a gradient' if passed else 'inputs want none', f'loss {float(loss.detach()):.5f} gradient {float(torch.sqrt(sum((g ** 2).sum() for g in found[device, passed].values()))):.5f}')
    right = found['cpu', True]
    for key in (('cpu', False), ('mps', True), ('mps', False)):
        off = {k: float((found[key][k] - g).norm() / (g.norm() + 1e-9)) for k, g in right.items()}
        print(key, 'largest relative difference from the CPU', sorted(((round(v, 4), k) for k, v in off.items()), reverse=True)[:5])


if __name__ == '__main__':
    main()
