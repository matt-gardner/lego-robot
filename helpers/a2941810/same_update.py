"""The new trainer (so101.grpo) against the old one (rl_sft.py): from the state after update 18 and the tries of update 19, both as grpo-2 saved them, does learning give the state after 19?
Reaches no play server and writes only into a scratch folder. Needs the GPU. usage: same_update.py SETTINGS.toml"""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from so101.grpo import Trainer, read_settings

SAME = Path(os.environ['LEGO_ROOT']) / 'outputs/grpo-2-same'


def main(settings):
    out = Path(tempfile.mkdtemp(prefix='same-', dir=Path(__file__).parent))
    os.link(SAME / 'before.pt', out / 'state.pt') if os.stat(SAME).st_dev == os.stat(out).st_dev else (out / 'state.pt').symlink_to(SAME / 'before.pt')
    trainer = Trainer(read_settings(settings), out)
    played = torch.load(SAME / 'played.pt', map_location='cpu', weights_only=False)
    trainer.update = played['update']
    print('the weights that played are these:', played['after'] == trainer.identity(), flush=True)
    found = trainer.learn(played)
    log = next(r for r in map(json.loads, (SAME.parent / 'grpo-2/log.jsonl').read_text().splitlines()) if r['update'] == played['update'])
    for key in ('applied', 'decisions', 'tries', 'mixed', 'learning_rate', 'next_learning_rate', 'change_mean', 'ratio_outside_clip', 'stored_apart_mean', 'policy_norm', 'policy_loss'):
        print(f'{key:22} old {log.get(key)}   new {found.get(key)}')
    before, after = (torch.load(SAME / f'{name}.pt', map_location='cpu', weights_only=False) for name in ('before', 'after'))
    for part, mine in (('learned', trainer.learns), ('mean', trainer.mean)):
        sums = np.zeros(3)
        for key, p in mine.items():
            old, new, first = after[part][key].double(), p.detach().cpu().double(), before[part][key].double()
            sums += [float((new - old).square().sum()), float((old - first).square().sum()), float(((new - first) * (old - first)).sum())]
        print(f'{part}: differs from the old result by {(sums[0] / sums[1]) ** .5:.2e} of the step itself (0: to the bit)', flush=True)
    a, b = after['learner'], trainer.learner.state()
    print('the next random numbers are the same:', a['rng'] == b['rng'], '| rate', a['optimizer']['param_groups'][0]['lr'], b['optimizer']['param_groups'][0]['lr'])
    (out / 'state.pt').unlink()


if __name__ == '__main__':
    main(sys.argv[1])
