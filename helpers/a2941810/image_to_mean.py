"""Once, between two starts of a lessons run: the image layers go on from their running mean, with their momentum at rest; everything else stays. night-3, Dec 30: at a third of the main rate 12 layers had jittered away from a good place (which_part.py). usage: image_to_mean.py RUN"""
import os
from pathlib import Path
import sys

import torch

out = Path(os.environ['LEGO_ROOT']) / 'outputs' / sys.argv[1]
state = torch.load(out / 'state.pt', map_location='cpu', weights_only=False)
image = [k for k in state['learned'] if 'vision_model' in k or 'connector' in k]
group = state['lessons']['param_groups'][1]['params']
assert len(image) == len(group), (len(image), len(group))
for k, number in zip(image, group):
    assert state['lessons']['state'][number]['exp_avg'].shape == state['learned'][k].shape, k
    state['learned'][k] = state['mean'][k].clone().to(state['learned'][k])
    state['lessons']['state'][number]['exp_avg'].zero_()
torch.save(state, out / 'state.part')
os.link(out / 'state.pt', out / 'state-before-image-to-mean.pt')
(out / 'state.part').replace(out / 'state.pt')
print('image layers to their mean:', len(image), 'tensors, step', state['step'])
