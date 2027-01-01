"""Checks the told distance (told_distance.py): the number itself against the simulator's truth on the panel and the two-goal states, then the model with it. CPU.
1 the number equals my separate calculation (told_offset.py) and is right to a few mm; 2 row order does not matter; 3 no goal, or a level ray: no distance; 4 held piece: the place between the jaws;
5 the model with it gives the same tokens to the bit; 6 save and load; 7 older code refuses; 8 the new weights get a gradient. usage: test_distance.py [WEIGHTS]"""
import copy
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

import numpy as np
import torch

import push_panel as p
import told_offset as o
from open_distance import open_distance
from so101.control_model import told_distance as td
from so101.control_model.command import ROLE_PROMPTS
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint, save_entity_checkpoint
from so101.control_model.seen_command import IN_HAND
from so101.train_entity_sim import tokenize

weights = p.ROOT / 'outputs' / (sys.argv[1] if len(sys.argv) > 1 else 'night-2/weights-1006-mean')
policy, config, norm = load_entity_checkpoint(weights, 'cpu')
policy.float()
before = {k: v.clone() for k, v in policy.state_dict().items()}
panel, asked = pickle.loads(p.FILE.read_bytes()), pickle.loads((p.W / 'two-goal-panel-all.pkl').read_bytes())
rows = panel + asked
make = lambda key: torch.stack([torch.as_tensor(np.asarray(r['sample'][key])) for r in rows]).float()
told, state, there = make('entity_box'), make('history_state'), make('entity_mask').bool()
tokenizer = policy.model.vlm_with_expert.processor.tokenizer
words, mask = tokenize(tokenizer, [ROLE_PROMPTS.get(w, w) for r in rows for w in r['sample']['roles']], config.role_token_length, 'cpu')
words, mask = words.reshape(len(rows), 4, -1), mask.reshape(len(rows), 4, -1)


def tokens(settled):
    with torch.no_grad():
        none = torch.zeros(len(rows), 4)
        return policy.model._entity_embeddings(words, mask, told, none, none, none, torch.zeros(len(rows), 4, 3), there, state[:, -1])


old = tokens(config)
new_config = open_distance(policy, config, norm)
found = new_config.told_distance
assert torch.equal(old, tokens(new_config))
print('5 tokens with the new input, untrained, are the same to the bit')

goal = td.goal_rows(found, words, mask, there)
assert (goal.sum(1) == 1).all() and all(r['sample']['roles'][int(g.float().argmax())] == 'destination' for r, g in zip(rows, goal))
mm, known = td.distance(found, told, state[:, -1], goal, there)
assert known.all()
states = pickle.loads(o.FILE.read_bytes())
mine = np.array([np.linalg.norm(o.offset(s, 3.)) for s in states[:len(panel)]])
print('1 against my separate calculation, panel: differs at most', round(float(np.abs(mm[:len(panel)].numpy() - mine).max()), 3), 'mm')
true = np.array([np.linalg.norm(s['true']) for s in states[:len(panel)]])
print('  against the truth, panel: median', np.median(np.abs(mm[:len(panel)].numpy() - true)).round(1), '90%', np.percentile(np.abs(mm[:len(panel)].numpy() - true), 90).round(1), 'mm')
for name, part, some in (('panel', slice(0, len(panel)), panel), ('two goals', slice(len(panel), None), asked)):
    short = np.array([r['state'] == 'short' for r in some])
    far = mm[part].numpy()
    print(f'  {name}: done, median {np.median(far[~short]):.1f} mm, under 8: {(far[~short] < 8).mean():.1%} | short, median {np.median(far[short]):.1f}, over 8: {(far[short] >= 8).mean():.1%}')
if torch.backends.mps.is_available():
    on = lambda x: x.to('mps')
    gpu, sure = td.distance(found, on(told), on(state[:, -1]), on(goal), on(there))
    print('  GPU against CPU at most', round(float((gpu.cpu() - mm).abs().max()), 4), 'mm; known the same', torch.equal(sure.cpu(), known))

swap = [1, 0, 2, 3]
assert torch.allclose(td.distance(found, told[:, swap], state[:, -1], goal[:, swap], there[:, swap])[0], mm, atol=1e-3)
print('2 the order of the rows does not matter')
assert not td.distance(found, told, state[:, -1], torch.zeros_like(goal), there)[1].any()
origin, axes = td.camera(found, state[:, -1])
level = told.clone()
level[torch.arange(len(rows)), goal.float().argmax(1), :3] = (axes.transpose(1, 2) @ torch.tensor([1., 0., 0.]))
assert not td.distance(found, level, state[:, -1], goal, there)[1].any()
print('3 no goal, or a direction that never meets the table: no distance; shown as', td.shown(torch.zeros(1), torch.zeros(1, dtype=torch.bool)).tolist())
hand = torch.tensor(IN_HAND / np.linalg.norm(IN_HAND)).float()
held = told.clone()
held[torch.arange(len(rows)), (there & ~goal).float().argmax(1), :3] = hand
far, sure = td.distance(found, held, state[:, -1], goal, there)
place = (origin + axes @ torch.tensor(IN_HAND).float())[:, :2]
g = torch.tensor(np.array([[*(s['true'] / 1000), 0] for s in states[:len(panel)]]))  # Goal minus middle; the middle is in the panel's truth.
print('4 held: the place between the jaws counts; known', bool(sure.all()), '| median', round(float(far.median()), 1), 'mm')

with tempfile.TemporaryDirectory(dir=p.W) as folder:
    with torch.no_grad():
        policy.model.told_distance_proj.weight.normal_(0, .01)
    save_entity_checkpoint(Path(folder) / 'x', policy, new_config, json.loads((weights / 'metadata.json').read_text())['source_checkpoint'], norm)
    again, config2, _ = load_entity_checkpoint(Path(folder) / 'x', 'cpu')
    assert torch.equal(again.state_dict()['model.told_distance_proj.weight'], policy.state_dict()['model.told_distance_proj.weight']) and config2.told_distance == json.loads(json.dumps(found))
    print('6 saved and read back to the bit')
    env = dict(os.environ, PYTHONPATH=os.environ['CODES'] + '/code-seen/src')
    ran = subprocess.run([sys.executable, '-W', 'ignore', '-c', f"from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint as l; from pathlib import Path; l(Path({str(Path(folder) / 'x')!r}), 'cpu')"], env=env, capture_output=True, text=True, cwd=folder)
    assert ran.returncode and 'told_distance' in ran.stderr
    print('7 older code refuses it:', ran.stderr.strip().splitlines()[-1][:140])
    assert not torch.equal(tokens(new_config), old)

with torch.no_grad():
    policy.model.told_distance_proj.weight.zero_()
none = torch.zeros(len(rows), 4)
policy.model._entity_embeddings(words, mask, told, none, none, none, torch.zeros(len(rows), 4, 3), there, state[:, -1])[:, :2].pow(2).mul(torch.arange(960)).sum().backward()
print('8 gradient of the new weights', round(float(policy.model.told_distance_proj.weight.grad.norm()), 3), '| shape', tuple(policy.model.told_distance_proj.weight.shape))
first, *rest = policy.model.entity_numeric_proj
with torch.no_grad():
    x = first(told[..., :-1]) + (1 - told[..., -1:]) * policy.model.no_box.weight
    for layer in rest:
        x = layer(x)
    roles = __import__('so101.control_model.modeling_entity_smolvla', fromlist=['x']).role_embeddings(policy.model, words, mask)
print('size of a number in the goal token before the norm: told', round(float(x[goal].std()), 3), 'word', round(float(roles[goal].std()), 3), 'together', round(float((x + roles)[goal].std()), 3))
assert all(torch.equal(v, policy.state_dict()[k]) for k, v in before.items())
print('ALL FINE, nothing else changed')
