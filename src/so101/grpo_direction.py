"""Which way an update went, so that updates can be compared: does one go on where the last one went, or is each mostly chance?

The optimizer carries a good part of its last step into the next, so the ways of neighbouring updates look alike even where their tries
say nothing in common. So besides the way itself this takes the tries' own gradient back out of the optimizer's running mean. Every
sixteenth number of the weights is enough: a cosine over ten million of them is exact to about .0003."""
from pathlib import Path

import torch

EVERY, KEEPS = 16, .9  # KEEPS: AdamW's share of the old running mean, see ``Learner``.


def looked_at(parameters, optimizer_state):
    """``parameters``: in the optimizer's order. ``optimizer_state``: its ``state_dict()``. What ``went`` needs, before and after an update."""
    some = lambda value: value.detach().flatten()[::EVERY].float().cpu().clone()
    state, found = optimizer_state['state'], dict(weights=[], mean=[], square=[], steps=0)
    for i, p in enumerate(parameters):
        own = state.get(i)
        found['weights'].append(some(p))
        found['mean'].append(some(own['exp_avg']) if own else torch.zeros_like(found['weights'][-1]))
        found['square'].append(some(own['exp_avg_sq']) if own else torch.zeros_like(found['weights'][-1]))
        found['steps'] = max(found['steps'], int(own['step']) if own else 0)
    return {name: torch.cat(value) if isinstance(value, list) else value for name, value in found.items()}


def went(before, after):
    """``way``: of the weights. ``gradient``: of this update's tries alone. ``step``: that gradient in the optimizer's units, where every number counts about alike. Each of length 1; None if nothing was applied."""
    steps = after['steps'] - before['steps']
    if steps < 1:
        return None
    gradient = after['mean'] - KEEPS ** steps * before['mean']
    found = dict(way=after['weights'] - before['weights'], gradient=gradient, step=gradient / (after['square'].sqrt() + 1e-12))
    length = float(found['way'].norm()) * EVERY ** .5
    return dict({name: value / value.norm().clamp(min=1e-30) for name, value in found.items()}, length=length, steps=steps)


def alike(a, b):
    """Cosines of two updates: 0 is nothing in common, 1 the same way."""
    return {name: round(float(a[name].float() @ b[name].float()), 4) for name in ('way', 'gradient', 'step')}


def remember(folder, update, now, last=None, **about):
    """Keeps it as ``update``.pt, 75 MB, and returns what the log says: how long the way was, and the cosines with the update before."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f'{update - 1}.pt'
    last = last or (torch.load(file, map_location='cpu', weights_only=True) if file.exists() else None)
    scale = len(now['way']) ** .5  # Half precision would lose numbers as small as these.
    torch.save(dict(now, update=update, **about, **{name: (now[name] * scale).half() for name in ('way', 'gradient', 'step')}), folder / f'{update}.pt')
    return dict(length=round(now['length'], 5), steps=now['steps'], like_the_last=alike({name: last[name].float() / last[name].float().norm() for name in ('way', 'gradient', 'step')}, now) if last else None)
