"""Can the model learn 8 TRAINING turned scenes by heart? Not a training run: nothing is saved but the scores.

From the given weights, whose image parts are open; the same scenes, order and noise for every variant.
usage: by_heart.py OUT.jsonl WEIGHTS NAME=open|frozen...     STEPS, SCENES, RATE, IMAGE_RATE, UNTIL (HHMM) in the environment"""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-next/src']  # With the right gradient of the first normalization.
import numpy as np
import torch
from torch.utils.data import default_collate

from so101.control_model.image_parts import ImageTraining
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import supervised_batch_losses

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
STEPS, SCENES, RATE, IMAGE_RATE, UNTIL = int(os.environ.get('STEPS', 200)), int(os.environ.get('SCENES', 8)), float(os.environ.get('RATE', 1e-4)), float(os.environ.get('IMAGE_RATE', 3e-5)), os.environ.get('UNTIL', '2043')
torch.mps.set_per_process_memory_fraction(24e9 / torch.mps.recommended_max_memory())
panel = pickle.loads((W / 'panels/training.pkl').read_bytes())
scenes = sorted({s for s in panel.states if panel.states.count(s) == 4})
chosen = [scenes[i] for i in np.random.default_rng(8).choice(len(scenes), SCENES, replace=False)]
keep = [i for i, s in enumerate(panel.states) if s in chosen]
small = copy.copy(panel)
for name in ('samples', 'states', 'where', 'seeds', 'robots', 'limits', 'piles'):
    setattr(small, name, [getattr(panel, name)[i] for i in keep])
small.draws = 2
for name, kind in (a.split('=') for a in sys.argv[3:]):
    policy, config, statistics = load_entity_checkpoint(ROOT / 'outputs' / sys.argv[2], 'mps')
    policy.train()
    policy.model.box_to_base = .78
    images = ImageTraining(policy, config.image_layers, IMAGE_RATE)
    own = set(images.own)
    main = [p for n, p in policy.named_parameters() if p.requires_grad and n not in own]
    if kind == 'frozen':
        for p in images.own.values():
            p.requires_grad_(False)
        images = None
    optimizer, rng, began, recent, sizes = torch.optim.AdamW(main, lr=RATE, weight_decay=1e-10), np.random.default_rng(1), time.time(), [], []
    late = False
    for step in range(STEPS + 1):
        late = time.strftime('%H%M') >= UNTIL or (W / 'rollouts_off').exists() or (W / 'by_heart_stop').exists()
        if step % 25 == 0 or late:
            score = small.evaluate(policy, config, 'mps', 'blind', (1., 1., .1), statistics, batch=8)['turned']
            row = dict(name=name, kind=kind, step=step, follows=score['follows'], off_deg=score['off_deg'], action_loss=round(float(np.mean(recent[-25:])), 4) if recent else None, sizes=[round(float(x), 2) for x in np.mean(sizes[-25:], 0)] if sizes else None,
                       seconds=round(time.time() - began), gpu_gb=round(torch.mps.driver_allocated_memory() / 1e9, 1))
            print(time.strftime('%T'), json.dumps(row), flush=True)
            with open(sys.argv[1], 'a') as file:
                file.write(json.dumps(row) + '\n')
        if late or step == STEPS:
            break
        some = [chosen[i] for i in rng.choice(SCENES, 4, replace=False)]
        index = [i for s in some for i, state in enumerate(small.states) if state == s]
        batch = default_collate([small.samples[i] for i in index])
        batch['images'] = batch['images'].float().div_(255)
        states = [small.states[i] for i in index]
        batch['noise_of'] = torch.tensor([states.index(s) for s in states])
        torch.manual_seed(step), torch.mps.manual_seed(step)
        optimizer.zero_grad(set_to_none=True)
        losses, _, _ = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, accumulate_gradients=True)
        size = float(torch.nn.utils.clip_grad_norm_(main, 10))
        if not np.isfinite(size) or not np.isfinite(float(losses['loss'])):
            raise SystemExit('not finite')
        optimizer.step()
        part = {}
        if images:
            part = images.step()
            images.zero_grad()
        sizes.append([size, part.get('connector', 0.), part.get('encoder', 0.)])
        recent.append(float(losses['action_loss']))
    del policy, optimizer, images, main
    torch.mps.empty_cache()
    if late:
        print('time is up', flush=True)
        break
