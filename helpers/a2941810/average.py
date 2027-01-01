"""One averaged set of weights: equal parts of round two's steps 670, 750 and 1,000. Fixed on Dec 25, 16:55, before any attempt with it."""
import hashlib
import json
from pathlib import Path
import shutil

import torch

O = Path('/Volumes/App Storage/lego-robot-data/outputs')
MEMBERS = [O / 'entity-sft-corrections-2-same-model/training', O / 'entity-sft-corrections-2-last-330/training/best', O / 'entity-sft-corrections-2-last-330/training/kept/013363']
OUT = O / 'entity-sft-corrections-2-average-670-750-1000'
assert json.loads((MEMBERS[1] / 'validation.json').read_text())['step'] == 13113
notes = [json.loads((m / 'metadata.json').read_text()) for m in MEMBERS]
assert all(n['normalization'] == notes[0]['normalization'] and n['source_checkpoint'] == notes[0]['source_checkpoint'] for n in notes), 'other scaling'
assert len({(m / 'entity_config.json').read_text() for m in MEMBERS}) == 1, 'other model'
states = [torch.load(m / 'model.pt', map_location='cpu', weights_only=True) for m in MEMBERS]
assert all(s.keys() == states[0].keys() for s in states)
mean, count = {}, dict(averaged=0, same=0)
for name, one in states[0].items():
    own = [s[name] for s in states]
    assert all(o.shape == one.shape and o.dtype == one.dtype for o in own), name
    if all(torch.equal(o, one) for o in own):
        mean[name] = one
        count['same'] += 1
    else:
        assert one.is_floating_point(), name
        mean[name] = (sum(o.double() for o in own) / len(own)).to(one.dtype)
        count['averaged'] += 1
size = lambda a, b: float(sum(((a[k].double() - b[k].double()) ** 2).sum() for k in a if a[k].is_floating_point()) ** .5)
print(count, 'boxes:', [k for k in mean if 'entity' in k and not torch.equal(mean[k], states[0][k])][:6])
print('distance between members', [round(size(states[i], states[j]), 3) for i, j in ((0, 1), (1, 2), (0, 2))], 'from the mean', [round(size(mean, s), 3) for s in states], 'finite', all(torch.isfinite(v).all().item() for v in mean.values() if v.is_floating_point()))
OUT.mkdir()
torch.save(mean, OUT / 'model.pt')
for name in ('entity_config.json', 'metadata.json'):
    shutil.copyfile(MEMBERS[0] / name, OUT / name)
(OUT / 'AVERAGE.json').write_text(json.dumps(dict(members=[dict(path=str(m), sha256=hashlib.sha256((m / 'model.pt').read_bytes()).hexdigest()) for m in MEMBERS], weights='equal', note='Not a training step. An evaluation candidate.'), indent=1))
print('saved', hashlib.sha256((OUT / 'model.pt').read_bytes()).hexdigest()[:12])
