"""By which way can the action part learn to use what the box and goal numbers say? By heart, on TRAINING states, the picture parts frozen; nothing is kept but the scores.

usage: by_heart2.py OUT.jsonl TASK=WAY...     TASK: turn (8 turned scenes) or goal (8 pushes with opposite goals)
WAY, joined by '+': base; mask (all inputs see each other); direct (the box and goal embeddings also added to the action tokens, starting at zero);
scaled (the outline's numbers times 10, the first layer's weights divided by it, so the model starts the same).
STEPS, SCENES, RATE, MICRO, GB, REST (pause after a step, as a share of its length) in the environment. Stops at rollouts_off or by_heart_stop."""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np
import torch
from torch import nn
from torch.utils.data import default_collate

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import supervised_batch_losses

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
number = lambda name, usual: type(usual)(os.environ.get(name, usual))
STEPS, SCENES, RATE, MICRO, GB, REST = number('STEPS', 200), number('SCENES', 8), number('RATE', 1e-4), number('MICRO', 4), number('GB', 10.5), number('REST', .4)
torch.mps.set_per_process_memory_fraction(GB * 1e9 / torch.mps.recommended_max_memory())
stop = lambda: (W / 'rollouts_off').exists() or (W / 'by_heart_stop').exists()


def cut(panel, chosen, draws=2):
    keep, small = [i for i, s in enumerate(panel.states) if s in chosen], copy.copy(panel)
    for name in ('samples', 'states', 'where', 'seeds', 'robots', 'limits', 'piles'):
        setattr(small, name, [getattr(panel, name)[i] for i in keep])
    small.draws = draws
    return small


class Direct(nn.Module):
    """The told piece's and the goal's embeddings, by role, straight to every action token. Zero at first."""
    def __init__(self, width, expert):
        super().__init__()
        self.first, self.last = nn.Linear(width, expert), nn.Linear(expert, expert)
        nn.init.zeros_(self.last.weight), nn.init.zeros_(self.last.bias)

    def forward(self, entities, used):
        return (self.last(nn.functional.silu(self.first(entities.float()))) * used[..., None]).sum(1, keepdim=True)


def rebuild(policy, ways):
    model, extra = policy.model, []
    if 'mask' in ways:
        model.entity_config = replace(model.entity_config, open_prefix=True)
    if 'scaled' in ways:
        first = model.entity_numeric_proj[0]
        factor = torch.ones(first.in_features, device=first.weight.device)
        factor[[2, 3, 4, 6, 7, 8]] = 10.
        with torch.no_grad():
            first.weight.div_(factor)
        first.register_forward_pre_hook(lambda m, i: (i[0] * factor,))
    if 'direct' in ways:
        expert = model.vlm_with_expert.expert_hidden_size
        way, held = Direct(model.entity_norm.normalized_shape[0], expert).to('mps'), {}
        embed, prefix, suffix = model._entity_embeddings, model._prefix_with_entities, model.embed_suffix
        def entity(*a):
            held['entities'] = embed(*a)
            return held['entities']
        def before(*a, **k):
            out = prefix(*a, **k)
            held['add'] = way(held['entities'], a[14].to('mps').float())
            return out
        def after(*a, **k):
            embs, pad, attention = suffix(*a, **k)
            return embs + held['add'].to(embs.dtype), pad, attention
        model._entity_embeddings, model._prefix_with_entities, model.embed_suffix = entity, before, after
        extra = list(way.parameters())
    return extra


def score(panel, task, policy, config, statistics):
    found = panel.evaluate(policy, config, 'mps', 'blind', (1., 1., .1), statistics, batch=8)
    return found['turned']['follows'] if task == 'turn' else found['separation']


for task, way in (a.split('=') for a in sys.argv[2:]):
    done = [json.loads(line) for line in open(sys.argv[1])] if Path(sys.argv[1]).exists() else []
    if any(r['task'] == task and r['way'] == way and r['steps'] == STEPS and r['step'] == STEPS for r in done):
        continue
    panel = pickle.loads((W / f"panels/{'training' if task == 'turn' else 'goal-training'}.pkl").read_bytes())
    several = sorted({s for s in panel.states if panel.states.count(s) >= (4 if task == 'turn' else 2)})
    chosen = [several[i] for i in np.random.default_rng(8).choice(len(several), SCENES, replace=False)]
    small = cut(panel, chosen)
    others = {} if task == 'turn' else {k: pickle.loads((W / f'panels/goal-{k}.pkl').read_bytes()) for k in ('far', 'near')}
    policy, config, statistics = load_entity_checkpoint(ROOT / 'outputs/entity-sft-corrections-2-same-model/training', 'mps')
    policy.train()
    policy.model.box_to_base = .78
    extra = rebuild(policy, way.split('+'))
    main = [p for p in policy.parameters() if p.requires_grad] + extra
    quick = extra + (list(policy.model.entity_numeric_proj.parameters()) if 'fast' in way.split('+') else [])  # These at EXTRA times the rate.
    slow = [p for p in main if all(p is not q for q in quick)]
    optimizer, rng, began, recent = torch.optim.AdamW([dict(params=slow), *([dict(params=quick, lr=RATE * number('EXTRA', 1.))] if quick else [])], lr=RATE, weight_decay=1e-10), np.random.default_rng(1), time.time(), []
    for step in range(STEPS + 1):
        if step == 0:
            print(way, 'trained numbers', sum(p.numel() for p in main), '| of them quick', sum(p.numel() for p in quick), '| box and goal embedding trained:', all(p.requires_grad for p in policy.model.entity_numeric_proj.parameters()), flush=True)
        if step % 50 == 0 or stop():
            row = dict(task=task, way=way, steps=STEPS, step=step, learned=score(small, task, policy, config, statistics), action_loss=round(float(np.mean(recent[-25:])), 4) if recent else None, seconds=round(time.time() - began), gpu_gb=round(torch.mps.driver_allocated_memory() / 1e9, 1))
            if step == STEPS:
                row.update({k: score(p, task, policy, config, statistics) for k, p in others.items()})
            print(time.strftime('%T'), json.dumps(row), flush=True)
            with open(sys.argv[1], 'a') as file:
                file.write(json.dumps(row) + '\n')
        if stop():
            raise SystemExit('asked to stop')
        if step == STEPS:
            break
        start = time.time()
        some = [chosen[i] for i in rng.choice(SCENES, 4, replace=False)]
        index = [i for s in some for i, state in enumerate(small.states) if state == s]
        batch = default_collate([small.samples[i] for i in index])
        batch['images'] = batch['images'].float().div_(255)
        states = [small.states[i] for i in index]
        batch['noise_of'] = torch.tensor([states.index(s) for s in states])
        torch.manual_seed(step), torch.mps.manual_seed(step)
        optimizer.zero_grad(set_to_none=True)
        losses, _, _ = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=MICRO, accumulate_gradients=True)
        size = float(torch.nn.utils.clip_grad_norm_(main, 10))
        if not np.isfinite(size) or not np.isfinite(float(losses['loss'])):
            raise SystemExit('not finite')
        optimizer.step()
        recent.append(float(losses['action_loss']))
        time.sleep(REST * (time.time() - start))
    del policy, optimizer, main, extra
    torch.mps.empty_cache()
