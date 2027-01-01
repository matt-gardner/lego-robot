"""The batches fast_mix2.py puts together from the new kinds of samples, against the stored batch the trainer is known to take: names, shapes, types. No model, no GPU, small."""
import json
import os
import sys

os.environ['DRY'] = '1'
import numpy as np
import torch
from torch.utils.data import default_collate

import fast_mix2 as f

fresh = torch.load(sys.argv[1], weights_only=False)
rows = f.pickle.loads(open(sys.argv[2], 'rb').read())
known = torch.load('mix-windows/0000.pt', weights_only=False)['corrections']
own = fresh[:8]
for i, x in enumerate(own):
    x['sample'].pop('images')
    x['number'] = 20000 + i
made = dict(default_collate([x['sample'] for x in own]), images=f.colour(torch.tensor([x['number'] for x in own])), noise_of=torch.arange(len(own)))
wrong = sorted(set(known) ^ set(made))
for k in set(known) & set(made):
    a, b = known[k], made[k]
    if isinstance(a, torch.Tensor):
        if a.shape[1:] != b.shape[1:] or (a.dtype != b.dtype and k != 'images'):
            wrong.append((k, tuple(a.shape), a.dtype, tuple(b.shape), b.dtype))
    elif len(b) != (4 if k == 'roles' else 8):
        wrong.append((k, len(b)))
digit = lambda image, c: ((image[:, 0, c, 5, 5] * 255 - 2) / 4).round().long()
back = digit(made['images'], 2) * 4096 + digit(made['images'], 0) * 64 + digit(made['images'], 1)
print('fresh against stored:', wrong or 'same names, shapes and types', '| picture numbers come back', back.tolist() == [x['number'] for x in own])
st = json.loads((f.ROOT / 'outputs' / f.l.WINNER / 'metadata.json').read_text())['normalization']
for i, r in enumerate(rows):
    r['number'] = i
scene = default_collate([f.turn_sample(r, st) for r in rows])
print('single windows:', len(rows), {g: sum(r['group'] == g for r in rows) for g in {r['group'] for r in rows}}, 'actions', tuple(scene['actions'].shape), 'finite', bool(torch.isfinite(scene['actions']).all()))
sys.exit(bool(wrong))
