"""Do the rounds of grpo-2 add up? The way of the weights in pieces: start (grpo-1/weights-5) -> 6 -> 10 -> 20 -> 25: how long each piece, how long all together, and whether the pieces point the same way (cosine; 0: no common direction). CPU. usage: way_of_weights.py"""
import os
from pathlib import Path

import torch

ROOT = Path(os.environ['LEGO_ROOT']) / 'outputs'
names = ['grpo-1/weights-5', 'grpo-2/weights-6', 'grpo-2/weights-10', 'grpo-2/weights-20', 'grpo-2/weights-25']
files = [torch.load(ROOT / n / 'model.pt', map_location='cpu', weights_only=True, mmap=True) for n in names]
keys = [k for k, v in files[0].items() if v.is_floating_point() and not torch.equal(v, files[-1][k])]
pieces, whole, length, dots = len(files) - 1, 0., 0., torch.zeros(len(files) - 1, len(files) - 1, dtype=torch.float64)
for k in keys:
    w = [f[k].double().flatten() for f in files]
    d = torch.stack([b - a for a, b in zip(w, w[1:])])
    dots += d @ d.T
    whole += float((w[-1] - w[0]).square().sum())
    length += float(w[0].square().sum())
size = dots.diag().sqrt()
print(len(keys), 'tensors changed; length of the weights', round(length ** .5, 1))
rounds = [1, 4, 10, 5]
for i in range(pieces):
    print(f'{names[i]} -> {names[i + 1]}: {size[i]:.4f}, a round {size[i] / rounds[i]:.5f}, times root of rounds {size[i] / rounds[i] ** .5:.5f}')
print('all together', round(whole ** .5, 4), '| if all pieces went one way', round(float(size.sum()), 4), '| if they had nothing in common', round(float(size.square().sum().sqrt()), 4))
print('cosines', [[round(float(dots[i, j] / size[i] / size[j]), 3) for j in range(pieces)] for i in range(pieces)])
