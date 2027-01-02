"""The run goes on from earlier weights: makes a state.pt from weights-N and keeps everything else. 262ce8a1, Jan 2 09:55Z, for the case that the weights after 47 are worse than those after 40. Nothing is deleted.
  weights and mean   weights-N and weights-N-mean
  optimizer          no momentum; its scale (exp_avg_sq) from MEMORY, a full state from before the change. Without any scale the first steps would go each number's full rate at once, some four times as far as an update goes now.
  numbering          goes on after the last update. tasks: what was played stays played; the starting points are those of update N, their counts begin anew, since the worse weights filled them.
  the log            every later line says ``goes_back_to`` N; the state before lies in states/.
usage: back_to.py N MEMORY-STATE.pt      with no trainer running"""
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

O, n, memory = Path(os.environ['LEGO_ROOT']) / 'outputs/grpo-2', int(sys.argv[1]), sys.argv[2]
assert not subprocess.run(['pgrep', '-f', r'^[^ ]*/venv/bin/python .*train_grpo\.py '], capture_output=True, text=True).stdout.strip(), 'a trainer runs'
now, old = (torch.load(f, map_location='cpu', weights_only=False) for f in (O / 'state.pt', memory))
update = now['update']
kept = O / f'states/state-{update}-link.pt'
assert kept.exists() and kept.stat().st_ino == (O / 'state.pt').stat().st_ino, 'keep the present state first'
assert json.loads((O / 'log.jsonl').read_text().splitlines()[-1])['update'] == update and not (O / 'played.pt').exists()
for part, folder in (('learned', f'weights-{n}'), ('mean', f'weights-{n}-mean')):
    own = torch.load(O / folder / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    for key, value in now[part].items():
        assert own[key].shape == value.shape
        now[part][key] = own[key].to(value.dtype).clone()
optimizer = old['learner']['optimizer']
for own in optimizer['state'].values():
    own['exp_avg'].zero_()
for group in optimizer['param_groups']:
    group['lr'] = 1e-6
now['learner'] = dict(now['learner'], optimizer=optimizer)
row = next(r for r in map(json.loads, (O / 'log.jsonl').read_text().splitlines()) if r['update'] == n)
levels = [1.5, 2.5, 3.5, 'rest']
now['tasks'] = dict(now['tasks'], level={kind: levels.index(said[0]) for kind, said in row['tasks']['level'].items()}, tries={})
now['goes_back_to'] = n
part = O / 'state.part'
torch.save(now, part)
part.replace(O / 'state.pt')
print('the run goes on after', update, 'with the weights after', n, '| starting points', now['tasks']['level'], '| kept', kept)
