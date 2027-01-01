"""The stored windows of the winner's own draw (mix-windows): what do their grasp answers do in the 15 rows that are carried out? With quick.py's measure. CPU, small."""
import json
from pathlib import Path

import numpy as np
import torch

import quick
from so101.trajectory_data import decode_actions

W = Path(__file__).parent
import os
st = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/clean-corrections/training/averaged/metadata.json').read_text())['normalization']
measure, found = quick.Quick(), {}
back = lambda x: np.concatenate((np.radians(x[..., :5]), (x[..., 5:] - 9.09) / 52.09), -1)  # The model's joint units to radians (21f1f7ff's scale for the jaws).
kinds_of = []
for n, file in enumerate(sorted((W / 'mix-windows').glob('[0-9]*.pt'))):
    x = torch.load(file, weights_only=False, mmap=True)
    for part, b in x.items():
        last = b['history_action'][:, -1].numpy() * np.asarray(st['action_std']) + np.asarray(st['action_mean'])
        plans = np.stack([decode_actions(a[..., :6], l.astype(np.float32), st) for a, l in zip(b['actions'].numpy(), last)])
        first, way, drop = measure(back(plans), back(last))
        kinds = quick.kind(first, way, drop)
        kinds_of.append((n, part, kinds.tolist()))
        for i, task in enumerate(b['task']):
            if task in ('grasp', 'pick up the object') or 'grasp' in task:
                soon = first[i] < 30 and first[i] >= 0
                found.setdefault('ordinary' if part == 'ordinary' else 'corrections', []).append((kinds[i], soon, int(first[i]), way[i]))
for part, own in found.items():
    names, counts = np.unique([k for k, *_ in own], return_counts=True)
    soon = [o for o in own if o[1]]
    print(part, len(own), 'grasp windows', {str(a): f'{c / len(own):.0%}' for a, c in zip(names, counts)}, '| begins to close in rows 0-14', f'{np.mean([0 <= f < 15 for _, _, f, _ in own]):.1%}', 'in rows 15-29', f'{np.mean([15 <= f < 30 for _, _, f, _ in own]):.1%}', '| of the waiting ones, close by row 29', f"{np.mean([o[1] for o in own if o[0] == 'waits']):.0%}")
(W / 'mix-windows-kinds.json').write_text(json.dumps(kinds_of))
