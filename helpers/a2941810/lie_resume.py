"""The real saved training state of round one, given the new layer, in the trainer's own order: everything lands where it belongs. One thrown-away step on the CPU; nothing is written. usage: lie_resume.py"""
import json, os, pickle, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src', '/Users/matt/lego-robot-sft-next/scripts']
import torch
from torch.utils.data import default_collate
from so101.control_model import modeling_entity_smolvla as m
from so101.train_entity_sim import supervised_batch_losses
from stage_rolling_continuation import add_model_parts
W, KEPT = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'outputs/entity-sft-corrections-1/training/kept/012363'; torch.set_num_threads(6); torch.manual_seed(0)
state = torch.load(KEPT / 'training_state.pt', map_location='cpu', weights_only=False); print('step', state['step'], '| parts', state['log'].get('model_parts'), '| box_sights', state['log'].get('box_sights'), '|', len(state['model']), 'tensors')
add_model_parts(state, lie_input=True); print('after: parts', state['log']['model_parts'], '|', len(state['model']), 'tensors,', len(state['optimizer']['state']), 'optimizer entries; all at the same step:', len({v['step'].item() for v in state['optimizer']['state'].values()}) == 1)
config = m.EntityModelConfig(history_steps=4, depth_input=False, current_rgb_only=True, box_sights=True, **state['log']['model_parts'])  # As train() makes it.
policy = m.load_smolvla(next((Path(os.environ['LEGO_ROOT']) / 'hf/hub/models--lerobot--smolvla_base/snapshots').iterdir())); m.attach_entity_modules(policy, config); policy.to('cpu').train(); policy.float()  # The trainer keeps the big model in bfloat16, which the CPU cannot run here.
names = [n for n, p in policy.named_parameters() if p.requires_grad]; print('same names in the same order:', names == list(state['model']), '| last', names[-2:])
optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-10); own = dict(policy.named_parameters())
with torch.no_grad():
    for n, v in state['model'].items(): own[n].copy_(v)
optimizer.load_state_dict(state['optimizer']); lr = state['log']['steps'][-1].get('learning_rate'); optimizer.param_groups[0]['lr'] = lr or 1e-4
print('shapes of all moments fit:', all(optimizer.state[own[n]]['exp_avg'].shape == own[n].shape for n in names), '| learning rate', lr)
S = pickle.loads((W / 'near/rendered.pkl').read_bytes())['train']['samples'][:8]; before = {n: p.detach().clone() for n, p in own.items() if p.requires_grad}
b = default_collate([dict(s) for s in S]); b['images'] = b['images'].float().div_(255)
losses = supervised_batch_losses(policy, b, config, 'cpu', 'blind', False, 1., 1., 1., .1)[0]; losses['loss'].backward()
g = policy.model.entity_lie.weight.grad; print('loss', round(float(losses['loss']), 4), '| gradient of the new layer, usual size', f'{g.pow(2).mean().sqrt():.2e}', 'against what its start assumes', f"{optimizer.state[policy.model.entity_lie.weight]['exp_avg_sq'].mean().sqrt():.2e}")
torch.nn.utils.clip_grad_norm_(own.values(), 10.); optimizer.step()
for n in ('model.entity_lie.weight', 'model.entity_numeric_proj.0.weight', 'model.entity_numeric_proj.2.weight', 'model.hidden_past.weight'): print(f'  one step moves {n}: {(own[n] - before[n]).abs().mean():.2e} on average, {(own[n] - before[n]).abs().max():.2e} at most')
print('all finite:', all(torch.isfinite(p).all().item() for p in own.values()))
