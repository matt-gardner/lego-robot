"""The weights, raw and mean, out of a saved state of a run, as the trainer writes them. CPU. usage: export_weights.py RUN-FOLDER STATE-FILE UPDATE"""
import json
from pathlib import Path
import sys

import torch

from so101.control_model.mask_head import attach_mask_head
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint, save_entity_checkpoint

out, file, update = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
state = torch.load(file, map_location='cpu', weights_only=False)
assert state['update'] == update, state['update']
source = Path(state['start'])
source = source if source.is_absolute() else out.parent / source
policy, config, normalization = load_entity_checkpoint(source, 'cpu')
policy.float().eval()
attach_mask_head(policy, state['masks']['model'])
own = dict(policy.named_parameters())
assert set(state['learned']) <= set(own)
base = json.loads((source / 'metadata.json').read_text())['source_checkpoint']
for name, values in ((f'weights-{update}', state['learned']), (f'weights-{update}-mean', state['mean'])):
    with torch.no_grad():
        for key, value in values.items():
            own[key].copy_(value)
    save_entity_checkpoint(out / name, policy, config, base, normalization, exist_ok=True)
    print('saved', out / name, len(values), 'tensors')
