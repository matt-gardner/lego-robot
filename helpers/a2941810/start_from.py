"""A staged run (not begun) that starts from the weights of a learning test instead of the parent's. Optimizer, sampler and picture part stay the parent's. usage: start_from.py RUN SAVED.pt"""
import json
import os
from pathlib import Path
import sys

import torch

sys.path[:0] = [os.environ['CODES'] + '/code-closing/scripts', os.environ['CODES'] + '/code-closing/src']
from stage_rolling_continuation import sha

run = Path(os.environ['LEGO_ROOT']) / 'outputs' / sys.argv[1]
file = run / 'training/training_state.pt'
assert not (run / 'training/sft_training.json').exists(), 'it has begun already'
receipt = json.loads((run / 'parent-receipt.json').read_text())
assert receipt['training_state_sha256'] == sha(file)
state, taught = torch.load(file, map_location='cpu', weights_only=False), torch.load(sys.argv[2], map_location='cpu', weights_only=True)
model = state['model']
missing = [name for name in model if name not in taught]
assert not missing, missing[:5]
apart = sum(float((taught[n].float() - v.float()).norm() ** 2) for n, v in model.items()) ** .5 / sum(float(v.float().norm() ** 2) for v in model.values()) ** .5
for name, value in model.items():
    assert taught[name].shape == value.shape and torch.isfinite(taught[name]).all(), name
    model[name] = taught[name].to(value.dtype)
state.pop('average', None)  # The new round begins its own.
new = file.with_name('new_state.pt')
torch.save(state, new)
new.replace(file)
receipt.update(weights_from=dict(file=sys.argv[2], sha256=sha(Path(sys.argv[2]))), training_state_sha256=sha(file), training_state_bytes=file.stat().st_size)
(run / 'parent-receipt.json').write_text(json.dumps(receipt, indent=2))
print(f'{len(model)} tensors put in, relative distance from the parent {apart:.4f}')
