"""Is the push goal's side still readable on the way through the model: in the box numbers, in the entity tokens, after the frozen language model? usage: read_goal.py NAME=WEIGHTS
States of the validation score (pushes and places), each with the goal boxes of other states put in, so that every state comes with many goals. Split by pile. Diagnosis only."""
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np
import torch
from lerobot.policies.common.vla_utils import make_att_2d_masks
from torch.utils.data import default_collate

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import supervised_batch_losses

W, ROOT, B, EACH = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 16, 8
torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
kept, about = pickle.loads((W / 'score/rendered.pkl').read_bytes()), json.loads((W / 'score/states.json').read_text())
samples, piles = kept['samples'], np.array(about['piles'])
use = [i for i, s in enumerate(samples) if s['task'] == 'push' and 'destination' in s['roles']]
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
place = lambda s, role: s['roles'].index(role)
rng, rows = np.random.default_rng(0), []
for i in use:
    s, k = samples[i], place(samples[i], 'destination')
    for j in rng.choice(use, EACH, replace=False):
        box = torch.as_tensor(s['entity_box']).clone()
        box[k] = torch.as_tensor(samples[j]['entity_box'])[place(samples[j], 'destination')]
        rows.append((i, dict(s, entity_box=box), k, place(s, 'object')))
goal, piece = (np.array([np.asarray(r[1]['entity_box'])[r[n]] for r in rows]) for n in (2, 3))
angle = np.arctan2(*(goal - piece)[:, :2].T[::-1])
state, pile = np.array([r[0] for r in rows]), piles[[r[0] for r in rows]]
say(len(use), 'pushes of', len(set(pile)), 'piles,', len(rows), 'rows | the goal box in standard deviations over all states:', (goal.std(0)).round(3).tolist(), '| piece box', piece.std(0).round(3).tolist())
for name, where in (a.split('=') for a in sys.argv[1:]):
    policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
    policy.float().eval()
    found = {'entity tokens': [], 'after the language model': []}
    with torch.no_grad():
        for low in range(0, len(rows), B):
            if (W / 'rollouts_off').exists():
                raise SystemExit('asked to stop')
            some = rows[low:low + B]
            batch = default_collate([r[1] for r in some])
            batch['images'] = batch['images'].to('mps').float() / 255
            o = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=2, inputs_only=True)
            prefix, pad, attention, _ = policy.model._prefix_with_entities(*o)
            (out, _), _ = policy.model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, attention), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
            n, at = o[-1].shape[1], torch.arange(len(some))
            for key, value in (('entity tokens', prefix), ('after the language model', out)):
                tail = value[:, -n:].float().cpu()
                found[key].append(torch.stack([tail[at, [r[2] for r in some]], tail[at, [r[3] for r in some]]], 1).numpy())
    held = np.array([hash_ % 4 == 0 for hash_ in (sum(map(ord, p)) for p in pile)])
    want = np.c_[np.cos(angle), np.sin(angle)]
    for title, x in (('box numbers', np.stack([goal, piece], 1)), *((k, np.concatenate(v)) for k, v in found.items())):
        flat = {'both tokens': x.reshape(len(x), -1), 'goal token alone': x[:, 0], 'piece token alone': x[:, 1]}
        between = [np.linalg.norm(x[state == i, 0][:, None] - x[state == i, 0][None], axis=-1).max() for i in set(state)]
        line = []
        for what, f in flat.items():
            m, d = f[~held].mean(0), f[~held].std(0) + 1e-6
            f = torch.tensor((f - m) / d).float()
            torch.manual_seed(0)
            net = torch.nn.Sequential(torch.nn.Linear(f.shape[1], 128), torch.nn.GELU(), torch.nn.Linear(128, 2))
            opt, y = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.1), torch.tensor(want).float()
            train = np.flatnonzero(~held)
            for step in range(1500):
                i = rng.choice(train, 128)
                loss = (net(f[i]) - y[i]).square().sum(1).mean()
                opt.zero_grad(), loss.backward(), opt.step()
            with torch.no_grad():
                a = np.arctan2(*net(f[held]).numpy().T[::-1])
            line.append(f'{what} {np.median(np.degrees(np.abs(np.angle(np.exp(1j * (a - angle[held])))))):.0f}')
        # How large is a change of the goal beside all that varies in this token?
        same = np.sqrt(np.mean([x[state == i, 0].var(0) for i in set(state)], 0)) / (x[:, 0].std(0) + 1e-6)
        share = np.sqrt(np.mean([x[state == i].var(0).sum() for i in set(state)]) / x.var(0).sum())
        say(f'{name:6} {title:26} median error of the side on unseen piles, degrees (guessing 90): ' + ', '.join(line) + f' | the goal alone makes {share:.0%} of the spread of both tokens over all states')
