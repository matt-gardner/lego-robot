"""The round's image parts end to end on the CPU: steps as in the trainer, average, saved, read back by the player's own code, same plan. Also the full state goes on. usage: average_check.py LAYERS"""
from dataclasses import replace
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np
import torch
from torch.utils.data import default_collate

from so101.control_model import modeling_entity_smolvla as m
from so101.control_model.image_parts import ImageTraining, open_image_parts
from so101.rollout_policy import BatchPolicy
from so101.short_round import RunningAverage
from so101.train_entity_sim import save_training_state, supervised_batch_losses

W, ROOT, N, LAYERS = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 2, int(sys.argv[1])
torch.set_num_threads(6)
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
corrections = pickle.loads((W / 'panels/training.pkl').read_bytes()).samples[:N]
other = [s for s, _ in pickle.loads((W / 'score/rendered.pkl').read_bytes())['cache'][:N]]
K = ROOT / 'outputs/entity-sft-corrections-2-same-model/training'
source = json.loads((K / 'metadata.json').read_text())['source_checkpoint']
gap = lambda a, b: f'{float(np.abs(a - b).max()):.5f}'


def decide(policy, config, statistics):
    """The player's own way to a plan."""
    was = policy.training
    policy.eval()
    plan = BatchPolicy((policy, config, statistics), device='cpu', sizes=(N,))._decide(corrections, [7, 8], 0.)[0]
    policy.train(was)
    return plan


policy, config, statistics = m.load_entity_checkpoint(K, 'cpu')
start = decide(policy, config, statistics)
policy.model.vlm_with_expert.lm_expert.float()
policy.model.box_to_base = .78
open_image_parts(policy.model, LAYERS)
config = replace(config, image_layers=LAYERS)
images = ImageTraining(policy, LAYERS, 1e-5, warmup=2)
rest = [p for n, p in policy.named_parameters() if p.requires_grad and n not in images.own]
optimizer, average = torch.optim.AdamW(rest, lr=3e-5, weight_decay=1e-10), RunningAverage(policy, 4, 0)
say(f'connector and {LAYERS} layers: {sum(p.numel() for p in images.own.values()) / 1e6:.1f} million; in the average', set(images.own) <= set(average.own))
policy.train()
for step in range(3):
    for samples, weight in ((other, 1.), (corrections, .5)):
        batch = default_collate(samples)
        batch['images'] = batch['images'].float()
        if batch['images'].max() > 1.5:
            batch['images'] /= 255
        (weight * supervised_batch_losses(policy, batch, config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=N)[0]['loss']).backward()
    torch.nn.utils.clip_grad_norm_(rest, 10)
    optimizer.step()
    sizes = images.step()
    images.zero_grad(), optimizer.zero_grad(set_to_none=True)
    average.update()
    say('step', step + 1, 'gradient', {k: round(v, 3) for k, v in sizes.items()}, 'moved by', {k: f'{v:.1e}' for k, v in images.change().items()})
own = decide(policy, config, statistics)
policy.eval()
with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    with average.in_place():
        mean = decide(policy, config, statistics)
        m.save_entity_checkpoint(folder / 'averaged', policy, config, source, statistics, exist_ok=True)
    m.save_entity_checkpoint(folder / 'last', policy, config, source, statistics, exist_ok=True)
    say('own weights untouched by saving the average', np.array_equal(decide(policy, config, statistics), own), '| plan of the average differs from the last by', gap(mean, own), 'and from the start by', gap(mean, start))
    for name, there in (('averaged', mean), ('last', own)):
        again, read, normal = m.load_entity_checkpoint(folder / name, 'cpu')
        plain = decide(again, read, normal)
        weights = dict(again.named_parameters())
        held = average.mean if name == 'averaged' else {n: p for n, p in policy.named_parameters() if p.requires_grad}
        say(name, 'read back: layers', read.image_layers, '| trained weights equal to the bit', all(torch.equal(weights[n], v) for n, v in held.items()), '| plan as in the trainer to the bit', np.array_equal(plain, there))
        again.float().eval()  # As the player and the scores hold it.
        say(name, 'as the player holds it, all in full precision: plan differs by', gap(decide(again, read, normal), there))
        del again
    frozen, read, normal = m.load_entity_checkpoint(K, 'cpu')
    half = decide(frozen, read, normal)
    say('for comparison, step 670 without image parts, half against full precision:', gap(decide(frozen.float().eval(), read, normal), half))
    del frozen
    save_training_state(folder / 'training_state.pt', policy, optimizer, 3, None, {}, average, images)
    state = torch.load(folder / 'training_state.pt', map_location='cpu', weights_only=False)
    fresh, *_ = m.load_entity_checkpoint(K, 'cpu')
    open_image_parts(fresh.model, LAYERS)
    back = ImageTraining(fresh, LAYERS, 1e-5, state['image_parts'], 2)
    say('state', round((folder / 'training_state.pt').stat().st_size / 1e9, 2), 'GB; image parts from it equal', all(torch.equal(back.own[n], p) for n, p in images.own.items()), '| steps taken', back.taken,
        '| optimizer entries', len(back.optimizer.state_dict()['state']), 'of', len(images.own), '| they are apart from the other weights', not set(images.own) & set(state['model']), '| in the saved average', set(images.own) <= set(state['average']['mean']))
