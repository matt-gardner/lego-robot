"""Do the newest weights load and play in the worker's own code, and what does a decision of Matt's page cost the GPU (driver's count for this process, beside the loop)? usage: try_newest.py REQUEST.npz"""
import os
from pathlib import Path
import sys
import time

import numpy as np

import play_worker as p
from attempts import gpu_seconds

info, arrays = p.unpack(Path(sys.argv[1]).read_bytes())
info.update(model='rl', episode='try-newest', first=True)
p.Tries.FILE = Path('/tmp/a294-tries.json')  # Not the worker's own list.
tries, player = p.Tries(), None
began = time.time()
player, answer, found = p.handle(player, info, arrays, tries)
print('first', answer, {k: v.shape for k, v in found.items()}, round(time.time() - began, 1), 's', flush=True)
time.sleep(.5)
seconds = lambda: gpu_seconds().get(os.getpid(), 0.)
before, walls = seconds(), []
for i in range(20):
    began = time.time()
    player, answer, found = p.handle(player, dict(info, seed=i + 1), arrays, tries)
    walls.append(time.time() - began)
time.sleep(.5)
import torch
print('a decision with its picture:', round(1e3 * (seconds() - before) / 20), 'ms of GPU,', round(1e3 * float(np.median(walls))), 'ms until the answer | finite', bool(np.isfinite(found['targets']).all()), '| graphics GB', round(torch.mps.driver_allocated_memory() / 1e9, 1), '| error', answer['error'], '| weights', answer['model'])
