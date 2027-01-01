"""Does a policy with the seen command use what it is told? Held-out windows, same pictures and noise: told the truth, told another window's direction and box, told with the training errors.
usage: control_seen.py WEIGHTS OUT.json      GPU; renders the windows twice (kept in panels-seen/held-*.pkl)."""
import copy
import json
import os
from pathlib import Path
import pickle
import sys

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np
import torch

from so101.control_model import dense_validation as d
from so101.control_model.dense_wrist_provider import DenseProvider
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.control_model.seen_command import Errors
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.sft_view import SftView, current

d.BATCH = 8
policy, config, statistics = load_entity_checkpoint(Path(sys.argv[1]), 'mps')
policy.eval()
assert config.seen_command and not config.box_sights
store = ROOT / 'data/sft-audited-20261226'
root = store / 'revisions' / current(store)
training = tuple(SftView(root).report['train_segments'])


def panel(name, errors):
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = errors
    made = d.DenseValidationPanel(EntityTrajectoryDataset(root, 50, config.history_steps, config.max_entities, normalization=statistics, excluded_sources=training, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=errors), provider, W / 'unused', 961000 + 100000, root)
    file = W / f'panels-seen/held-{name}.pkl'
    if file.exists():
        made.cache, made.members, made.commands = pickle.loads(file.read_bytes())
    else:
        made.build()
        file.write_bytes(pickle.dumps((made.cache, made.members, made.commands)))
    return made


exact, wrong = panel('exact', Errors()), panel('errors', Errors(**json.loads((W / 'seen-errors.json').read_text())))
change = [float((a['images'].float() - b['images'].float()).abs().mean()) for (a, _), (b, _) in zip(exact.cache, wrong.cache)]
print('the two renderings differ by', round(max(change), 4), 'of 255 at most on average over a picture;', sum(c > 0 for c in change), 'of', len(change), 'pictures')
assert max(change) < 1 and all(a['roles'] == b['roles'] and torch.equal(a['history_state'], b['history_state']) for (a, _), (b, _) in zip(exact.cache, wrong.cache))
wrong.cache = [(dict(a, entity_box=b['entity_box']), seed) for (a, seed), (b, _) in zip(exact.cache, wrong.cache)]  # The same pictures for all.
shape = exact.cache[0][0]['entity_box'].shape
print('numbers told per window', tuple(shape), '| of the piece, with a box:', round(float(np.mean([s['entity_box'][0, 7] for s, _ in exact.cache])), 2), '| visible flag told anywhere:', any(bool(s['entity_visibility'].any()) for s, _ in exact.cache))


def swapped(what):
    """Every window gets the numbers of another recording's window of the same command. ``what``: which of the eight."""
    rng, made = np.random.default_rng(0), copy.copy(exact)
    made.cache = []
    for i, (sample, seed) in enumerate(exact.cache):
        others = [j for j, c in enumerate(exact.commands) if c == exact.commands[i] and exact.members[j]['recording'] != exact.members[i]['recording'] and exact.cache[j][0]['roles'] == sample['roles']]
        box = sample['entity_box'].clone()
        box[:, what] = exact.cache[others[rng.integers(len(others))]][0]['entity_box'][:, what]
        made.cache.append((dict(sample, entity_box=box), seed))
    return made


found = {}
for name, made in (('told the truth', exact), ('direction and box of another window', swapped(slice(0, 8))), ('only the direction of another', swapped(slice(0, 3))), ('only the box of another', swapped(slice(3, 8))), ('told with the training errors', wrong)):
    draws = []
    with torch.no_grad():
        for draw in range(2):
            sampled, recorded = made.sampled_actions(policy, config, 'mps', 'blind', (1., 1., .1), draw)
            draws.append(np.abs(sampled - recorded))
    error = np.mean(draws, 0)
    a = d.action_error(error, made.commands)
    found[name] = dict(all=round(a['arm_degrees'], 3), **{k: round(v['arm_degrees'], 3) for k, v in a['by_command'].items()}, windows=error[..., :5].mean((1, 2)).round(3).tolist())
    print(f'{name:38}', {k: v for k, v in found[name].items() if k != 'windows'}, flush=True)
Path(sys.argv[2]).write_text(json.dumps(dict(found, members=[m['id'] for m in exact.members], frames=[m['source_frame'] for m in exact.members], commands=exact.commands)))
