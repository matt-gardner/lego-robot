"""The winner with the weights of a learning test put in: a model folder that closing_check.py, lie_probe.py and the panels can load. usage: as_model.py SAVED.pt NAME      -> outputs/NAME/training/averaged"""
import os
from pathlib import Path
import shutil
import sys

import torch

out = Path(os.environ['LEGO_ROOT']) / 'outputs'
winner, new = out / 'clean-corrections/training/averaged', out / sys.argv[2] / 'training/averaged'
state = torch.load(winner / 'model.pt', map_location='cpu', weights_only=True)
taught = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
print('names not in the winner', [k for k in taught if k not in state][:5], '| only in the winner, language and picture part aside', [k for k in state if k not in taught and '.vlm.' not in k][:5])
moved = {}
for name, value in taught.items():
    if name in state:
        assert state[name].shape == value.shape, name
        kept = value.to(state[name].dtype)
        if not torch.isfinite(kept).all():  # Too large for the 16 bits it was kept in.
            print(name, 'stays the winner\'s, whose largest value is', float(state[name].abs().max()), '| where it is finite, largest change', float((kept - state[name])[torch.isfinite(kept)].abs().max()))
            continue
        moved[name] = float((kept.float() - state[name].float()).norm() / state[name].float().norm().clamp_min(1e-9))
        state[name] = kept
new.mkdir(parents=True, exist_ok=False)
for file in winner.iterdir():
    if file.name != 'model.pt':
        shutil.copy2(file, new / file.name)
torch.save(state, new / 'model.pt')
print(new, '|', len(moved), 'tensors; moved most, relative:', [(k[-60:], round(v, 3)) for k, v in sorted(moved.items(), key=lambda x: -x[1])[:4]])
