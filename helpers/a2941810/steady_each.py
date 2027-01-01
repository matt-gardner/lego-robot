"""The panel of steady turns hand by hand: how far eight plans of one state differ in the wrist's turn after 0.5, 1 and 1.7 s. Beside it, from the inputs: is the piece's box told (in view)?
usage: steady_each.py OUT.json NAME=WEIGHTS-BELOW-OUTPUTS ...      GPU, about a minute; the first model is the comparison. Not for choosing weights."""
import json
import os
from pathlib import Path
import pickle
import sys

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np
import torch

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.same_state import SteadyTurn

panel = pickle.loads((W / 'panels-seen/steady.pkl').read_bytes())
seen = np.array([bool(s['entity_box'][0, 7] > 0) for s in panel.samples])
found = {}
for name, weights in (a.split('=') for a in sys.argv[2:]):
    policy, config, statistics = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.eval()
    each = []
    with torch.no_grad():
        for sample, seed, limits in zip(panel.samples, panel.seeds, panel.limits):
            each.append(SteadyTurn([sample], [seed], [limits], panel.draws).evaluate(policy, config, 'mps', 'blind', (1., 1., .1), statistics)['steady']['spread_deg'])
    each = np.array(each)
    found[name] = dict(each=each.tolist(), seen=seen.tolist())
    rms = lambda rows: np.sqrt((rows ** 2).mean(0)).round(2).tolist()
    print(f'{name:10} all {rms(each)} | in view ({seen.sum()}) {rms(each[seen])} median {np.median(each[seen], 0).round(2).tolist()} | not in view ({(~seen).sum()}) {rms(each[~seen])}', flush=True)
    del policy
    torch.mps.empty_cache()
first, *others = found
for name in others:
    a, b = (np.array(found[k]['each'])[:, 1] for k in (first, name))
    print(f'{name} against {first}, after 1 s: more spread in {int((b > a).sum())} of {len(a)} | share of the added variance from hands without view {((b ** 2 - a ** 2)[~seen].sum() / (b ** 2 - a ** 2).sum()):.0%}')
    for i in np.argsort(a ** 2 - b ** 2)[:8]:
        print(f'   hand {i:2} {"in view" if seen[i] else "NOT in view"}  {a[i]:.1f} -> {b[i]:.1f}')
Path(sys.argv[1]).write_text(json.dumps(found))
