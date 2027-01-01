"""Every turn answer as the fast trainer now teaches it, decoded from the last order the MODEL is told, for a check by somebody else against the motion files. CPU.
usage: taught_rows.py OUT.npz ROWS.pkl..."""
import json
import pickle
import sys

import numpy as np

import fast_mix2 as f
import lie_probe as l

st = json.loads((l.ROOT / 'outputs' / l.WINNER / 'metadata.json').read_text())['normalization']
out = {k: [] for k in ('id', 'rows', 'last_applied_deg', 'taught_deg')}
for file in sys.argv[2:]:
    for r in pickle.loads(open(file, 'rb').read()):
        if r.get('wanted') is None or r.get('applied') is None:
            continue
        r.setdefault('number', 0)
        last = np.asarray(r['sample']['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])
        taught = f.decode_actions(f.turn_sample(r, st)['actions'][..., :6], last.astype(np.float32), st)
        for k, v in zip(out, (r['id'], file, last, taught)):
            out[k].append(v)
np.savez(sys.argv[1], **{k: np.asarray(v) for k, v in out.items()})
print(len(out['id']), 'answers', np.asarray(out['taught_deg']).shape)
