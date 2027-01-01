"""How much do box, goal and picture carry in the ORDINARY recordings? Each is taken from another recording of the same command; error of the plan, by command and by time left to go. usage: shortcut.py NAME=WEIGHTS
And where the action tokens look, layer by layer. Nothing is trained."""
from collections import defaultdict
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

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
from so101.trajectory_data import decode_actions

W, ROOT, B = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 16
torch.mps.set_per_process_memory_fraction(10e9 / torch.mps.recommended_max_memory())
kept = pickle.loads((W / 'score/rendered.pkl').read_bytes())
samples, seeds = map(list, zip(*kept['cache']))
commands = np.array([s['task'] for s in samples])
rng, other = np.random.default_rng(3), np.zeros(len(samples), int)
for c in set(commands):
    own = rng.permutation(np.flatnonzero(commands == c))
    other[own] = np.roll(own, len(own) // 2)


def changed(i, what):
    s, o = samples[i], samples[other[i]]
    if what == 'picture':
        return dict(s, images=o['images'])
    if what == 'arm':
        return dict(s, history_state=o['history_state'], history_action=o['history_action'])
    if what == 'past':  # The older three frames; position now and the last command stay.
        state, action = s['history_state'].clone(), s['history_action'].clone()
        state[:-1], action[:-1] = state[-1:], action[-1:]
        return dict(s, history_state=state, history_action=action)
    role = dict(piece='object', goal='destination').get(what)
    if role is None or role not in s['roles'] or role not in o['roles']:
        return s
    out = dict(s)
    for name in ('entity_box', 'entity_visibility', 'entity_camera_position'):
        value = torch.as_tensor(s[name]).clone()
        value[s['roles'].index(role)] = torch.as_tensor(o[name])[o['roles'].index(role)]
        out[name] = value
    return out


for name, where in (a.split('=') for a in sys.argv[1:]):
    policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
    policy.float().eval()
    result = {}
    with isolated_evaluation(policy, 'mps'), torch.no_grad():
        for what in () if os.environ.get('LOOK') else ('own', 'piece', 'goal', 'picture', 'past'):
            errors = []
            for low in range(0, len(samples), B):
                if (W / 'rollouts_off').exists():
                    raise SystemExit('asked to stop')
                index = range(low, min(low + B, len(samples)))
                batch = default_collate([changed(i, what) for i in index])
                chosen = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=B, window_seeds=[seeds[i] for i in index], sample_actions=True)
                last = np.stack([np.asarray(samples[i]['history_action'])[-1] for i in index]) * st['action_std'] + st['action_mean']
                real = decode_actions(np.stack([np.asarray(samples[i]['actions'])[:, :6] for i in index]), last, st)
                errors.append(np.abs(decode_actions(chosen.float().cpu().numpy(), last, st) - real)[..., :5])
            result[what] = np.concatenate(errors)
    unit = {c: result['own'][commands == c].mean() for c in sorted(set(commands))} if result else {}
    still = np.array([np.abs(np.asarray(s['actions'])[:, :6]).mean() for s in samples])
    for c in unit:
        m = commands == c
        print(time.strftime('%T'), f'{name} {c:6} {m.sum():3} windows | error with own inputs = 1.00 | after 0.5 s / the whole plan, with another recording\'s ' + ', '.join(f'{w}: {result[w][m][:, :15].mean() / result["own"][m][:, :15].mean():.2f} / {result[w][m].mean() / unit[c]:.2f}' for w in result if w != 'own'), flush=True)
    if result:
        np.savez(W / f'shortcut-{name}.npz', commands=commands, **result)

    # Attention of the action tokens: share that goes to each group of input tokens, by layer.
    sums, calls = defaultdict(list), [0]
    vlm = policy.model.vlm_with_expert
    inner = vlm.eager_attention_forward if hasattr(vlm, 'eager_attention_forward') else None
    interface = vlm.get_attention_interface()
    tokens = {}
    prefix_of = policy.model._prefix_with_entities
    def prefix(*a, **k):
        out = prefix_of(*a, **k)
        n = out[0].shape[1]
        e, h = a[14].shape[1], a[5].shape[1]
        image = 64 * len(a[0])
        tokens.update(image=slice(0, image), words=slice(image, n - e - h - 1), joints=slice(n - e - h - 1, n - e - h), past=slice(n - e - h, n - e), entities=slice(n - e, n), total=n, roles=roles)
        return out
    def watched(mask, batch, head, q, k, v, **more):
        if q.shape[1] == 50 or q.shape[1] > tokens['total']:
            rows = q[:, -50:].transpose(1, 2).float()
            keys = k.transpose(1, 2).float()
            keys = keys.repeat_interleave(rows.shape[1] // keys.shape[1], 1)
            score = rows @ keys.transpose(2, 3) / head ** .5
            score = score.masked_fill(~mask[:, None, -50:, :keys.shape[2]].bool(), -1e9).softmax(-1).mean((1, 2))
            for group in ('image', 'words', 'joints', 'past'):
                sums[calls[0] % 16, group].append(score[:, tokens[group]].sum(1).cpu().numpy())
            for role in ('object', 'destination'):
                at = [r.index(role) if role in r else None for r in tokens['roles']]
                sums[calls[0] % 16, role].append(np.array([float(score[i, tokens['entities'].start + p]) if p is not None else np.nan for i, p in enumerate(at)]))
            calls[0] += 1
        return interface(mask, batch, head, q, k, v, **more)
    policy.model._prefix_with_entities, vlm.get_attention_interface = prefix, lambda: watched
    with isolated_evaluation(policy, 'mps'), torch.no_grad():
        for c in ('grasp', 'push'):
            sums.clear()
            calls[0] = 0
            index = np.flatnonzero(commands == c)[:16]
            roles = [samples[i]['roles'] for i in index]
            supervised_batch_losses(policy, default_collate([samples[i] for i in index]), config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=16, window_seeds=[seeds[i] for i in index], sample_actions=True)
            print(c, 'attention of the action tokens by layer, percent:', {g: [round(100 * float(np.nan_to_num(np.nanmean(np.concatenate(sums[l, g]))))) if sums.get((l, g)) else None for l in range(16)] for g in ('image', 'words', 'joints', 'past', 'object', 'destination')}, flush=True)
