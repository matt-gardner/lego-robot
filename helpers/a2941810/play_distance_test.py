"""Can the play worker play a model with the told distance, and does the number reach the plan? A trial checkpoint: night-2's mean with the input added, its weights not zero. Uses the GPU for some seconds, about 3 GB. usage: play_distance_test.py [WEIGHTS below outputs]"""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

import play_worker as w
from open_distance import open_distance

os.environ.pop('RECORDINGS', None)
info, arrays = w.unpack((w.W / 'play-request-rl.npz').read_bytes())
print('request', {k: info.get(k) for k in ('kind', 'command', 'target', 'goal', 'model', 'recording', 'first')})
place = np.asarray(arrays['body_poses'])[-1][int(info['target']), :2]


def plays(weights):
    player, moves = w.Player(weights), {}
    for name, mm in (('near', 4.), ('far', 60.)):
        told = dict(info, id=name, kind='act', command='push', goal=[float(place[0]) + mm / 1000, float(place[1])], first=True, episode=f'test-{name}')
        answer, found = player.answer(told, arrays)
        assert answer['error'] is None and found['targets'].shape == (16, 6) and np.isfinite(found['targets']).all() and found['mask'].shape == (240, 320)
        moves[name] = found['targets']
    print(weights, 'plays; model', answer['model'][-40:], answer['seconds'], '| distance in the model', player.loaded[1].told_distance is not None)
    return moves


if len(sys.argv) > 1:
    plays(sys.argv[1])
    sys.exit()
plain = plays(w.BEST)
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint, save_entity_checkpoint
import torch

source = w.ROOT / 'outputs' / w.BEST
policy, config, norm = load_entity_checkpoint(source, 'cpu')
with tempfile.TemporaryDirectory(dir=w.W) as folder:
    for spread in (0., .5):
        config = open_distance(policy, config, norm)
        with torch.no_grad():
            policy.model.told_distance_proj.weight.normal_(0, 1).mul_(spread)
        trial = Path(folder) / f'trial-{spread}'
        save_entity_checkpoint(trial, policy, config, json.loads((source / 'metadata.json').read_text())['source_checkpoint'], norm)
        shutil.copyfile(source / 'mask_head.pt', trial / 'mask_head.pt')
        found = plays(str(trial))
        print('  new weights', spread, '| plan differs from the model without it by at most, rad:', {k: round(float(np.abs(found[k] - plain[k]).max()), 5) for k in plain})
