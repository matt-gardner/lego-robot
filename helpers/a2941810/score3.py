"""Scores weights as a run does, from pictures rendered long ago: ordinary error, separation, turning on both panels. usage: score3.py OUT.json NAME=WEIGHTS[+reset]...
``+reset`` puts the first normalization of the opened part back to the base model's, whose gradient was wrong in round three. Stops at rollouts_off."""
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np
import torch
from torch.utils.data import default_collate

from so101.control_model.dense_validation import action_error
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.off_path import robot_of
from so101.same_state import SameState
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
from so101.trajectory_data import decode_actions, load_trajectory

W, ROOT, B = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 8
torch.mps.set_per_process_memory_fraction(12e9 / torch.mps.recommended_max_memory())
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
kept, about = pickle.loads((W / 'score/rendered.pkl').read_bytes()), json.loads((W / 'score/states.json').read_text())
panels = {name: pickle.loads((W / f'panels/{name}.pkl').read_bytes()) for name in ('training', 'validation')}
windows = json.loads((W / 'score/windows.json').read_text())
robot = robot_of(load_trajectory(ROOT / 'data/trajectories' / windows[0]['trajectory']))
state = object.__new__(SameState)
state.samples, state.states, state.seeds, state.limits, state.where, state.piles, state.draws = kept['samples'], kept['states'], kept['seeds'], kept['limits'], about['moments'], about['piles'], 2
state.robots = [robot] * len(state.samples)
WEIGHTS = (1., 1., .1)
out = Path(sys.argv[1])
found = json.loads(out.read_text()) if out.exists() else {}
FAULTY = ('layer_norm1.weight', 'layer_norm1.bias')
for name, where in (part.split('=') for part in sys.argv[2:]):
    if name in found:
        continue
    policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where.removesuffix('+reset'), 'mps')
    if where.endswith('+reset'):
        first = [n for n in dict(policy.named_parameters()) if n.endswith(tuple(f'vision_model.encoder.layers.{len(policy.model.vlm_with_expert.get_vlm_model().vision_model.encoder.layers) - config.image_layers}.{x}' for x in FAULTY))]
        base = torch.load(ROOT / 'outputs/entity-sft-corrections-2-same-model/training/model.pt', map_location='cpu', weights_only=True, mmap=True)
        own = dict(policy.named_parameters())
        assert len(first) == 2, first
        with torch.no_grad():
            for n in first:
                own[n].copy_(base[n].float())
        say('reset', first)
    policy.eval()
    sampled, recorded = [], []
    with isolated_evaluation(policy, 'mps'), torch.no_grad():
        for low in range(0, len(kept['cache']), B):
            if (W / 'rollouts_off').exists():
                raise SystemExit('asked to stop')
            samples, seeds = zip(*kept['cache'][low:low + B])
            batch = default_collate(list(samples))
            chosen = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., *WEIGHTS, micro_batch_size=B, window_seeds=seeds, sample_actions=True)
            last = batch['history_action'].numpy()[:, -1] * st['action_std'] + st['action_mean']
            sampled.append(decode_actions(chosen.float().cpu().numpy(), last, st))
            recorded.append(decode_actions(batch['actions'].numpy()[..., :6], last, st))
    sampled, recorded = np.concatenate(sampled), np.concatenate(recorded)
    error = action_error(np.abs(sampled - recorded), kept['commands'], sampled)
    result = dict(degrees=round(error['arm_degrees'], 3), by_command={k: round(v['arm_degrees'], 2) for k, v in error['by_command'].items()})
    same = state.evaluate(policy, config, 'mps', 'blind', WEIGHTS, st, batch=B)
    result.update(separation=same['separation'], separation_by={k: v['separation'] for k, v in same.items() if isinstance(v, dict) and 'separation' in v})
    result['turning'] = {k: p.evaluate(policy, config, 'mps', 'blind', WEIGHTS, st, batch=B)['turned']['follows'] for k, p in panels.items()}
    found[name] = result
    out.write_text(json.dumps(found, indent=1))
    say(name, json.dumps(result))
    del policy
    torch.mps.empty_cache()
