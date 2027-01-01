"""The base from which my turn answers were counted against the base the model is given (its last order), for all stored turn rows. No GPU."""
import json, pickle
import numpy as np
import lie_probe as l
from so101.trajectory_data import encode_joints
st = json.loads((l.ROOT/'outputs'/l.WINNER/'metadata.json').read_text())['normalization']; s, m = np.asarray(st['action_std']), np.asarray(st['action_mean'])
for f in ('lie-probe.pkl', 'lie-probe-more.pkl', 'turns-new.pkl'):
    rows = [r for r in pickle.loads(open(f, 'rb').read()) if r.get('applied') is not None]
    d = np.array([encode_joints(r['applied'], r['limits']).astype(float) - (np.asarray(r['sample']['history_action'])[-1] * s + m) for r in rows])
    print(f, len(rows), 'mine minus the model\'s last order, degrees by joint: mean', d.mean(0).round(2).tolist(), '| size, middle', np.median(abs(d), 0).round(2).tolist(), '| 95%', np.percentile(abs(d), 95, 0).round(2).tolist())
