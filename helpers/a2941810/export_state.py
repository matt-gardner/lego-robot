"""The running mean and the raw weights of a saved lessons state as folders to play with, as lessons.py saves them at its KEEP steps. CPU. usage: export_state.py RUN      -> RUN/weights-STEP and RUN/weights-STEP-mean"""
import dataclasses
import json
import os
import sys

import torch

from rl_sft import ROOT, attach_mask_head, load_entity_checkpoint, open_encoder, save_entity_checkpoint

out = ROOT / 'outputs' / sys.argv[1]
state = torch.load(out / 'state.pt', map_location='cpu', weights_only=False)
policy, config, normalization = load_entity_checkpoint(ROOT / 'outputs' / state['start'], 'cpu')
policy.float().eval()
layers = int(os.environ.get('IMAGE_LAYERS', 4))
open_encoder(policy, layers)
config = dataclasses.replace(config, image_layers=policy.model.open_image_layers)
attach_mask_head(policy, state['masks']['model'])
params = dict(policy.named_parameters())
source = json.loads((ROOT / 'outputs' / state['start'] / 'metadata.json').read_text())['source_checkpoint']
for part, name in (('learned', f"weights-{state['step']}"), ('mean', f"weights-{state['step']}-mean")):
    if (out / name).exists():
        print('there already:', name)
        continue
    with torch.no_grad():
        for key, value in state[part].items():
            params[key].copy_(value)
    save_entity_checkpoint(out / name, policy, config, source, normalization)
    print('saved', out / name)
