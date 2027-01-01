"""The real weights with the new, still empty layer: exactly the same plans? CPU. usage: lie_zero.py"""
import json, os, pickle, sys
from dataclasses import replace
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
import numpy as np
import torch
from torch.utils.data import default_collate
from so101.control_model import modeling_entity_smolvla as m
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
W = Path(__file__).parent; torch.set_num_threads(6)
policy, config, st = m.load_entity_checkpoint(Path(os.environ['LEGO_ROOT']) / 'outputs/entity-sft-corrections-1/training/kept/012363', 'cpu'); policy.float().eval()
S = pickle.loads((W / 'near/rendered.pkl').read_bytes())['eval']['samples'][:4]
def plan():
    b = default_collate([dict(s) for s in S]); b['images'] = b['images'].float().div_(255)
    with isolated_evaluation(policy, 'cpu'), torch.no_grad(): return supervised_batch_losses(policy, b, policy.model.entity_config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=4, window_seeds=[961000] * 4, sample_actions=True).numpy()
before = plan()
policy.model.entity_config = replace(config, lie_input=True); policy.model.entity_lie = torch.nn.Linear(2, 960, bias=False); torch.nn.init.zeros_(policy.model.entity_lie.weight)
same = plan(); print('empty layer: largest difference in the plan', np.abs(same - before).max())
with torch.no_grad(): policy.model.entity_lie.weight.normal_(0, .01)
moved = plan(); policy.model.use_lie = False; off = plan()
print('weights of 0.01 at random: plan changes by', np.abs(moved - before).mean().round(4), 'spreads; switched off again:', np.abs(off - before).max())
import tempfile
with tempfile.TemporaryDirectory() as d:
    policy.model.use_lie = True; m.save_entity_checkpoint(Path(d), policy, policy.model.entity_config, json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/entity-sft-corrections-1/training/kept/012363/metadata.json').read_text())['source_checkpoint'], st, exist_ok=True)
    policy, config, _ = m.load_entity_checkpoint(Path(d), 'cpu'); policy.float().eval(); print('saved and loaded: lie_input', config.lie_input, 'largest difference', np.abs(plan() - moved).max())
