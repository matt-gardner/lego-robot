"""usage: name_weights.py [--do] SET_OR_WORK...   Fills correction.weights of answers whose entry names neither weights nor a recording's own state, as the correction view demands. Only trajectory.json's entry changes; ids and motion do not.
From a play: the weights that played (correction.policy.weights). Made by the planner: "planner start". Also a start from rest in a pile that does not lie as in the recording it names is no recording's state: it becomes a planner start.
"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

B = Path('/mnt/data/lego-planner-takeover')
O, do = B / 'other-commands', '--do' in sys.argv
known = {}


def lies_as_recorded(folder, name):
    path = B / 'data/trajectories' / name / 'motion.npz'
    if name not in known:
        known[name] = np.load(path, allow_pickle=False)['body_poses_xyz_wxyz'][0] if path.exists() else None
    with np.load(folder / 'motion.npz', allow_pickle=False) as motion:
        return known[name] is not None and np.array_equal(motion['body_poses_xyz_wxyz'][0], known[name])


for name in [argument for argument in sys.argv[1:] if argument != '--do']:
    count = Counter()
    for path in sorted((O / name / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
        doc = json.loads(path.read_text())
        entry = doc['correction']
        played = (entry.get('policy') or {}).get('weights')
        if entry.get('weights') is not None:
            count['named already'] += 1
            continue
        if entry.get('source_state') == 'recording':
            if entry['recording'].endswith('/none') or lies_as_recorded(path.parent, entry['recording']):
                count['a recording\'s state' if not entry['recording'].endswith('/none') else 'recording, of a pile placed anew: left as it is'] += 1
                continue
            del entry['source_state']
        entry['weights'] = played or dict(name='planner start')
        count[f"now {entry['weights']['name']}, {entry['made']}"] += 1
        if do:
            real = path.resolve()
            partial = real.with_suffix('.partial')
            partial.write_text(json.dumps(doc))
            os.replace(partial, real)
    print(name, 'CHANGED' if do else 'would change', dict(count))
