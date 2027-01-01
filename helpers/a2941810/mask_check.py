"""The open mask on the real weights of step 670: does a changed goal box now change what the model makes of the picture, and do unused places change nothing? usage: mask_check.py"""
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
from dataclasses import replace

import torch
from lerobot.policies.common.vla_utils import make_att_2d_masks
from torch.utils.data import default_collate

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import supervised_batch_losses

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
policy, config, _ = load_entity_checkpoint(ROOT / 'outputs/entity-sft-corrections-2-same-model/training', 'mps')
policy.float().eval()
model, rows = policy.model, pickle.loads((W / 'panels/plans-EVALUATION-ONLY-far.pkl').read_bytes())[:4]


def look(samples):
    batch = default_collate(samples)
    batch['images'] = batch['images'].to('mps').float() / 255
    o = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=2, inputs_only=True)
    prefix, pad, attention, _ = model._prefix_with_entities(*o)
    (out, _), _ = model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, attention), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
    return out.float().cpu(), pad.cpu(), o


with torch.no_grad():
    samples = [r['sample'] for r in rows]
    moved, unused = [], []
    for s in samples:
        k, empty = s['roles'].index('destination'), [i for i, u in enumerate(s['entity_mask'].tolist()) if not u]
        box = s['entity_box'].clone()
        box[k, :2] += .5
        moved.append(dict(s, entity_box=box))
        box = s['entity_box'].clone()
        box[empty] = 3.
        unused.append(dict(s, entity_box=box))
    for opened in (False, True):
        model.entity_config = replace(model.entity_config, open_prefix=opened)
        a, pad, _ = look(samples)
        b, c = look(moved)[0], look(unused)[0]
        size = a[:, :64].norm(dim=-1).mean()
        print('open' if opened else 'as before', '| goal box moved: the 64 picture tokens change by', f'{(a - b)[:, :64].norm(dim=-1).mean() / size:.2%} of their length', '| unused places changed: used tokens change by', float((a - c)[pad].abs().max()), '| unused places per sample', [int((~s['entity_mask']).sum()) for s in samples])
        if opened:
            print('the picture tokens with the open mask against the old one:', f'{(a - before)[:, :64].norm(dim=-1).mean() / size:.0%} of their length')
        before = a
