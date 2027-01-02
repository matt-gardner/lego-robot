"""The model's inputs and one log-probability for saved decisions of grpo-2, on the CPU: run with two checkouts on PYTHONPATH and compare the printed lines. usage: inputs_same.py"""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

import so101
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.control_model.rl_update import Path as Drawn, current_log_probs
from so101.rollout_policy import BatchPolicy

root = Path(os.environ['LEGO_ROOT']) / 'outputs'
loaded = load_entity_checkpoint(root / 'grpo-1/weights-5', 'cpu')
loaded[0].float().eval()
loaded[0].model.box_to_base = .78
loaded[0].model.rl_train_full_model = True
acting = BatchPolicy(loaded, device='cpu')
groups = torch.load(root / 'grpo-2-same/played.pt', map_location='cpu', weights_only=False, mmap=True)['groups']
rows = [e.decisions[k] for group in groups for e in group[:1] for k in (0, len(e.decisions) // 2)][:16]
digest, numbers = hashlib.sha256(), []
for low in range(0, 16, 8):
    some = rows[low:low + 8]
    torch.manual_seed(0)
    seen = acting.observation([d['sample'] for d in some])
    for value in seen:
        for t in value if isinstance(value, list) else [value]:
            digest.update(t.detach().cpu().contiguous().numpy().tobytes())
    with torch.no_grad():
        numbers.append(current_log_probs(loaded[0].model._rl_velocity_function(seen), Drawn(torch.stack([d['latents'] for d in some], 1), .3), torch.tensor([d['rows'] for d in some])).numpy())
digest2 = hashlib.sha256(np.concatenate([n.ravel() for n in numbers]).tobytes())
print('SAME?', digest.hexdigest()[:20], digest2.hexdigest()[:20], float(np.mean([n.mean() for n in numbers])), so101.__path__[0][-30:])
