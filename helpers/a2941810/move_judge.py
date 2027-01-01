"""Judges the acceptance test: right step, checkpoint readable, weights really moved, pace and scores beside the check before the move. usage: move_judge.py"""
import json
import os
from pathlib import Path
import torch

O = Path(os.environ['LEGO_ROOT']) / 'outputs'
new, old, source = O / 'move-test-a2941810/training', O / 'seen-check-a2941810/training', O / 'depth-mask-image/training'
for name, folder in (('new place', new), ('before', old)):
    doc, scores = json.loads((folder / 'sft_training.json').read_text()), json.loads((folder / 'validation_history.json').read_text())
    rows = [json.loads(line) for line in open(folder / 'windows.jsonl')]
    print(name, 'windows of steps', rows[0]['step'], '-', rows[-1]['step'], len(rows))
    print('  receipt', {k: v for k, v in doc.items() if isinstance(v, (int, float, str)) and any(w in k for w in ('step', 'second', 'status', 'peak', 'stop', 'sha', 'gb'))})
    print('  scores', json.dumps(scores)[-700:])
for f in sorted(new.rglob('*.pt')):
    state = torch.load(f, map_location='cpu', weights_only=False)
    print('read back', f.relative_to(new), round(f.stat().st_size / 1e6), 'MB', (list(state)[:4], state.get('step')) if isinstance(state, dict) else type(state))
a, b = (torch.load(p / 'model.pt', map_location='cpu', weights_only=False) for p in (new, source))
a, b = (x.get('model', x) for x in (a, b))
same = [k for k in b if k in a and torch.is_tensor(a[k]) and a[k].shape == b[k].shape]
print('tensors', len(same), 'changed by training', sum(not torch.equal(a[k], b[k]) for k in same), 'all finite', all(torch.isfinite(a[k]).all().item() for k in same if a[k].is_floating_point()))
