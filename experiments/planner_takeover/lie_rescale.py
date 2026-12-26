"""What a rescaling of the lie inputs that leaves the output unchanged would do. usage: lie_rescale.py AUDIT_DIR LAYERS.npz (needs torch; reads training states, runs no model)

Input c times s, column c of the first layer over s: same output. The gradient of the column grows s-fold, Adam's step does not depend on the gradient's size, so the column moves as far as before, which counts s times as much.
Weight decay is relative to the weight, so it is unchanged. Adam's moments have to be carried over: first times s, second times s squared.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path('/mnt/dockyard/lego-robot-data/outputs')
NAMES = ('x', 'y', 'size', '(xx-yy)/2', 'xy', 'z', 'zz', 'xz', 'yz')
rows = [row for name in ('ordinary', 'corrections') for line in (Path(sys.argv[1]) / f'{name}.jsonl').read_text().splitlines() for row in [json.loads(line)] if 'error' not in row]
sights = np.array([row['sight'] for row in rows])
kind = np.array(['ordinary' if row['set'].startswith('ordinary') else 'correction' for row in rows])
spread = np.sqrt(np.mean([sights[kind == k].var(0) for k in ('ordinary', 'correction')], 0))  # Both kinds count the same.
target = spread[[0, 1]].mean()
s = target / spread
print(f'{len(rows)} moments; spread of x and y {target:.3f}; s brings every number to that spread')
print('number     spread   s      value 99.9% and greatest (absolute)   after scaling     greatest in spreads from the middle')
for c, name in enumerate(NAMES):
    v = np.abs(sights[:, c])
    print(f'{name:<10} {spread[c]:.4f}  {s[c]:5.1f}   {np.percentile(v, 99.9):.3f}  {v.max():.3f}                    {np.percentile(v, 99.9) * s[c]:.2f}  {v.max() * s[c]:.2f}          {(np.abs(sights[:, c] - sights[:, c].mean()) / spread[c]).max():.1f}')
rounded = np.array([1, 1, *(2 ** np.round(np.log2(s[2:5]))), 1, *(2 ** np.round(np.log2(s[6:])))])
print('rounded to powers of two (exact in floating point), direction left alone:', dict(zip(NAMES, rounded.astype(int).tolist())))
for words, path in (('670', OUT / 'entity-sft-corrections-2-same-model/training/training_state.pt'), ('G', OUT / 'depth-mask-image/training/training_state.pt')):
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    log, group = state['log'], state['optimizer']['param_groups'][0]
    names = list(state['model'])
    index = names.index('model.entity_numeric_proj.0.weight')
    slot = state['optimizer']['state'][index]
    w, m, v = (t.float().numpy() for t in (state['model'][names[index]], slot['exp_avg'], slot['exp_avg_sq']))
    print(f"\n== {words}: step {state['step']}, learning rate now {group['lr']:.2e}, eps {group['eps']}, decay {group['weight_decay']}; adam steps {float(slot['step']):.0f}")
    config = log['run_config']
    print('   settings:', {key: value for key, value in config.items() if any(word in key for word in ('clip', 'grad', 'lr', 'warm', 'decay', 'sight', 'steps'))})
    print('   transitions:', [{key: value for key, value in item.items() if not isinstance(value, (dict, list))} for item in log.get('rolling_transitions', [])][:12])
    steps = log['steps']
    print('   last step holds:', {key: value for key, value in steps[-1].items() if not isinstance(value, (dict, list))})
    keys = [key for key in steps[-1] if 'grad' in key and isinstance(steps[-1][key], (int, float))]
    for key in keys:
        values = np.array([step[key] for step in steps[-2000:] if isinstance(step.get(key), (int, float))])
        print(f'   {key}, last {len(values)} steps: 5/50/95/100% {np.percentile(values, [5, 50, 95, 100]).round(3).tolist()}')
    total = np.sqrt(sum(float(slot_['exp_avg_sq'].float().sum()) for slot_ in state['optimizer']['state'].values()))
    print(f'   typical length of the whole gradient (from Adam) {total:.4f}')
    print('   number    weight length  gradient length  after scaling   root of Adam second moment, middle   step as share of the weight')
    for c, name in enumerate(NAMES):
        g = np.sqrt(v[:, c].sum())
        step = group['lr'] * np.abs(m[:, c]) / (np.sqrt(v[:, c]) + group['eps'])
        print(f'   {name:<10} {np.linalg.norm(w[:, c]):6.3f}        {g:.5f}          {g * rounded[c]:.5f}          {np.median(np.sqrt(v[:, c])):.2e}                 {np.linalg.norm(step) / np.linalg.norm(w[:, c]):.1e}')
    scaled = np.sqrt(total ** 2 - (v[:, :9].sum(0)).sum() + (v[:, :9].sum(0) * rounded ** 2).sum())
    print(f'   whole gradient after scaling {scaled:.4f} ({scaled / total:.3f} times)')
