"""How does the picture get into the action part (coordinator, 06:52Z)? What learns on the way, how large the parts of the prefix are, and where the action part looks. Processor, one denoising step at the start and one near the end. usage: lie_path.py WEIGHTS [STATES=16]"""
from collections import Counter, defaultdict
import pickle
import sys

import numpy as np
import torch

import lie_probe as l

where, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16
rows = [r for r in pickle.loads(l.FILE.read_bytes()) if r['group'] == 'V turned']
rows = [rows[i] for i in np.random.default_rng(2).permutation(len(rows))[:count]]
loaded = l.model_of(where, 'cpu')
policy = loaded[0]
model, expert = policy.model, policy.model.vlm_with_expert
learns = defaultdict(Counter)
for name, p in policy.named_parameters():
    part = 'picture encoder' if 'vision_model' in name else 'connector (picture -> language width)' if 'connector' in name else 'language model' if '.vlm.' in name else 'action part, its keys and values from the picture side' if 'lm_expert' in name and any(k in name for k in ('k_proj', 'v_proj')) and int(name.split('layers.')[1].split('.')[0]) % 2 else 'action part, rest' if 'lm_expert' in name else 'other: ' + name.removeprefix('model.').split('.')[0]
    learns[part]['learns' if p.requires_grad else 'frozen'] += p.numel()
print({k: dict(v) for k, v in learns.items()})
inputs = l.observation(loaded, rows, 'cpu')
layout = {}
embed = model._prefix_with_entities


def keep(*a, **k):
    out = embed(*a, **k)
    prefix, pad = out[0], out[1]
    pictures = 64 * len(a[0])
    words, history = a[2].shape[1], a[5].shape[1]
    ends = np.cumsum([0, pictures, words, prefix.shape[1] - pictures - words - history - a[7].shape[1], history, a[7].shape[1]])
    layout.update(names=['picture', 'words', 'state', 'history', 'direction and box'], ends=ends, pad=pad.numpy(), attention=out[2].numpy())
    size = torch.linalg.vector_norm(prefix.float(), dim=-1).numpy()
    print('prefix', tuple(prefix.shape), '| length of a token at the entry, middle:', {n: round(float(np.median(size[:, x:y][pad.numpy()[:, x:y]])), 1) for n, x, y in zip(layout['names'], ends, ends[1:]) if pad.numpy()[:, x:y].any()})
    return out


model._prefix_with_entities = keep
seen, usual = [], expert.eager_attention_forward


def watch(mask, batch, head_dim, q, k, v):
    if q.shape[1] < k.shape[1] or q.shape[1] == 50 and k.shape[1] != 50:  # The actions ask.
        groups = expert.num_attention_heads // expert.num_key_value_heads
        K, V = (x[:, :, :, None].expand(-1, -1, -1, groups, -1).reshape(*x.shape[:2], -1, head_dim).transpose(1, 2).float() for x in (k, v))
        Q = q.transpose(1, 2).float()
        score = (Q @ K.transpose(2, 3)) / head_dim ** .5
        score = score.masked_fill(~mask[:, None, :, :K.shape[2]].bool(), -1e30)
        seen.append((score.softmax(-1).numpy(), V.numpy(), torch.linalg.vector_norm(K, dim=-1).mean((0, 1)).numpy()))
    return usual(mask, batch, head_dim, q, k, v)


expert.eager_attention_forward = watch
piece = np.zeros((len(rows), 64), bool)  # Of the 8 x 8 picture tokens: those over the told box. The picture fills the lower six rows.
for i, r in enumerate(rows):
    x, y, w, h = r['sample']['entity_box'].sum(0)[3:7]
    for t in range(64):
        a, b = t % 8 / 8, (t // 8 - 2) / 6
        piece[i, t] = a < x + w / 2 and a + 1 / 8 > x - w / 2 and b < y + h / 2 and b + 1 / 6 > y - h / 2
print('picture tokens over the piece:', piece.sum(1).tolist(), 'of 48 that show the picture')
with torch.no_grad():
    velocity = model._rl_velocity_function(inputs)
    noise = torch.stack([torch.randn((50, 32), generator=torch.Generator().manual_seed(i)) for i in range(len(rows))])
    seen.clear()
    velocity(noise, torch.ones(len(rows)))
total = defaultdict(list)
for layer, (share, value, key) in enumerate(seen):
    line = {}
    for name, x, y in [*zip(layout['names'], layout['ends'], layout['ends'][1:]), ('actions', layout['ends'][-1], share.shape[-1])]:
        if y <= x:
            continue
        part = share[..., x:y]
        came = np.linalg.norm(part @ value[:, :, x:y], axis=-1).mean()
        line[name] = (round(100 * float(part.sum(-1).mean()), 1), round(float(came), 3))
        total[name].append(line[name])
        if name == 'picture':
            own = np.array([part[i][..., piece[i]].sum(-1).mean() for i in range(len(rows))])
            fair = np.array([part[i][..., 16:].sum(-1).mean() * piece[i].sum() / 48 for i in range(len(rows))])
            line['of it at the piece'] = (round(100 * float(own.mean()), 2), f'{float((own / np.maximum(fair, 1e-9)).mean()):.1f}x its area')
            total['piece'].append((100 * float(own.mean()), float((own / np.maximum(fair, 1e-9)).mean())))
    print(f'layer {layer:2} {"both" if layer % 2 == 0 else "cross"} | attention in % , what comes from there (length)', line)
print('all layers:', {k: tuple(np.mean(v, 0).round(2)) for k, v in total.items()})
