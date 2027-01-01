"""How far the loop's running mean has moved from its first weights, beside how far C-1 moved from night-3; and that mean written as weights that can be played.
CPU. usage: how_far.py STATE.pt FROM-WEIGHTS EARLIER-WEIGHTS OUT-WEIGHTS"""
import json
import os
from pathlib import Path
import shutil
import sys

import torch

O = Path(os.environ['LEGO_ROOT']) / 'outputs'


def main():
    state = torch.load(sys.argv[1], map_location='cpu', weights_only=False, mmap=True)
    load = lambda name: torch.load(O / name / 'model.pt', map_location='cpu', weights_only=False, mmap=True)
    whole, earlier = load(sys.argv[2]), load(sys.argv[3])
    print('model.pt holds', type(whole).__name__, len(whole), list(whole)[:3], '| step', state['step'], '| learned', len(state['mean']), list(state['mean'])[:3])
    named = whole if all(torch.is_tensor(v) for v in whole.values()) else next(v for v in whole.values() if isinstance(v, dict) and len(v) > 100)
    before = earlier if named is whole else next(v for v in earlier.values() if isinstance(v, dict) and len(v) > 100)
    find = lambda key: next((k for k in (key, 'model.' + key, key.removeprefix('model.'), 'policy.' + key) if k in named), None)
    groups, missing, changed = {}, [], dict(named)
    for key, value in state['mean'].items():
        k = find(key)
        if k is None or k not in before or before[k].shape != value.shape:
            missing.append(key)
            continue
        group = 'image' if 'vision_model' in key or 'connector' in key else 'distance' if 'told_distance' in key else 'rest'
        a, b, c = value.float(), named[k].float(), before[k].float()
        d = state['learned'][key].float()
        row = groups.setdefault(group, [0., 0., 0., 0.])
        for i, x in enumerate((a - b, b - c, b, d - b)):
            row[i] += float(x.double().pow(2).sum())
        changed[k] = value.to(named[k].dtype).clone()
    for group, (moved, c1, size, raw) in groups.items():
        print(f'{group}: mean moved {moved ** .5:.4f}, raw weights {raw ** .5:.4f}, C-1 had moved {c1 ** .5:.4f} (mean = {100 * (moved / c1) ** .5:.1f}% of it), length {size ** .5:.1f}')
    print('not found:', len(missing), missing[:5])
    assert not missing
    out = O / sys.argv[4]
    shutil.copytree(O / sys.argv[2], out, ignore=shutil.ignore_patterns('model.pt'))
    if named is not whole:
        key = next(k for k, v in whole.items() if v is named)
        changed = {**whole, key: changed}
    torch.save(changed, out / 'model.pt')
    print('written', out, json.dumps(sorted(p.name for p in out.iterdir())))


if __name__ == '__main__':
    main()
