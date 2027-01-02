"""Directions of the updates of grpo-2 against each other, by starts an update. Updates from before the trainer kept them come from saved states.
usage: directions.py            the table of cosines of all kept updates
       directions.py OLD NEW    makes directions/N.pt from two states of neighbouring updates"""
import json
import os
from pathlib import Path
import sys

import torch

from so101.grpo_direction import alike, looked_at, remember, went

FOLDER = Path(os.environ['LEGO_ROOT']) / 'outputs/grpo-2/directions'


def look(file):
    state = torch.load(file, map_location='cpu', weights_only=False, mmap=True)
    return state['update'], looked_at(list(state['learned'].values()), state['learner']['optimizer'])


if sys.argv[2:]:
    (a, old), (b, new) = look(sys.argv[1]), look(sys.argv[2])
    assert b == a + 1, (a, b)
    row = next(r for r in map(json.loads, (FOLDER.parent / 'log.jsonl').read_text().splitlines()) if r['update'] == b)
    print(b, remember(FOLDER, b, went(old, new), starts=row['groups'], tries=row['tries']))
    raise SystemExit
found = {}
for file in sorted(FOLDER.glob('*.pt'), key=lambda f: int(f.stem)):
    d = torch.load(file, map_location='cpu', weights_only=True)
    found[d['update']] = dict(d, **{name: d[name].float() / d[name].float().norm() for name in ('way', 'gradient', 'step')})
pairs = {}
for a in found:
    for b in found:
        if a < b <= a + 5 and found[a]['starts'] == found[b]['starts']:
            got = alike(found[a], found[b])
            pairs.setdefault((found[a]['starts'], b - a), []).append(got)
            print(f"{a} and {b}, {found[a]['starts']} starts: {got}")
for (starts, apart), own in sorted(pairs.items()):
    print(f'{starts} starts, {apart} apart, {len(own)} pairs: mean', {name: round(sum(p[name] for p in own) / len(own), 4) for name in own[0]})
