"""Weights between the winner and another model. usage: half_way.py WEIGHTS SHARE NAME      -> outputs/NAME/training/averaged"""
import os, shutil, sys
from pathlib import Path
import torch
O = Path(os.environ['LEGO_ROOT']) / 'outputs'; winner, other, new, t = O / 'clean-corrections/training/averaged', O / sys.argv[1], O / sys.argv[3] / 'training/averaged', float(sys.argv[2])
a, b = (torch.load(p / 'model.pt', map_location='cpu', weights_only=True) for p in (winner, other)); assert a.keys() == b.keys()
for k in a: a[k] = a[k] if torch.equal(a[k], b[k]) else (a[k].float() * (1 - t) + b[k].float() * t).to(a[k].dtype)
new.mkdir(parents=True); [shutil.copy2(f, new / f.name) for f in winner.iterdir() if f.name != 'model.pt']; torch.save(a, new / 'model.pt'); print(new, t)
