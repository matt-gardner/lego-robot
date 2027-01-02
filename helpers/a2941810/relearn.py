"""The same update learned again from its saved state and tries, on the GPU as the trainer does, with and without reading off the halves; the weights after it number by number against each other and against what the run saved. 262ce8a1, Jan 2 10:0xZ.
Needs the code that learned it (59f52876): PYTHONPATH of that checkout. usage: relearn.py STATE-BEFORE.pt PLAYED.pt STATE-AFTER.pt [halves|plain ...]     10 min or more each way on the GPU"""
import json
from pathlib import Path
import sys
import tempfile
import time

import torch

from so101.grpo import Trainer, read_settings

before, played, after, *ways = sys.argv[1:]
config = Path(sys.modules['so101.grpo'].__file__).parents[2] / 'configs/grpo-2.toml'
saved = torch.load(after, map_location='cpu', weights_only=False, mmap=True)
first = None
for way in ways or ('halves', 'plain'):
    with tempfile.TemporaryDirectory(prefix='relearn-', dir='/Volumes/App Storage/lego-robot/data/outputs/scratch-a2941810') as out:
        Path(out, 'state.pt').symlink_to(before)
        trainer = Trainer(read_settings(config), out)
        z = torch.load(played, map_location='cpu', weights_only=False)
        assert z['update'] == trainer.update + 1 and z['after'] == trainer.identity(), 'not the weights that played'
        trainer.update += 1
        if way == 'plain':
            own = trainer.learner.several
            trainer.learner.several = lambda *a, halves=None, **k: own(*a, **k)
        began = time.time()
        found = trainer.learn(z)
        print(way, f'{time.time() - began:.0f} s', json.dumps({k: found.get(k) for k in ('change_mean', 'ratio_outside_clip', 'decisions', 'halves_alike', 'passes')}), flush=True)
        now = {k: p.detach().cpu() for k, p in trainer.learns.items()}
        start = torch.load(before, map_location='cpu', weights_only=False, mmap=True)['learned']
        def far(a, b):
            return sum(float((a[k] - b[k]).double().square().sum()) for k in a) ** .5
        way_here, way_run = ({k: v[k] - start[k] for k in start} for v in (now, saved['learned']))
        print(f"  {way} against what the run saved: apart {far(now, saved['learned']):.2e} of a step of {far(now, start):.2e}; cosine of the two steps", round(sum(float((way_here[k].double() * way_run[k].double()).sum()) for k in start) / far(now, start) / far(saved['learned'], start), 6), flush=True)
        if first:
            print(f'  {way} against the other way: apart {far(now, first):.2e}', flush=True)
        first = first or now
        del trainer, z
        torch.mps.empty_cache()
print('RELEARNED', flush=True)
