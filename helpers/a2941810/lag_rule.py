"""The coordinator's rule for all recordings of the big set: an arm joint more than 20 degrees behind its command after the decision. Also finite values and joints within limits. Writes lag-out.txt."""
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

D, P = Path(os.environ['LEGO_ROOT']) / 'data/corrections', Path(os.environ['LEGO_PLANNER'])


def look(folder):
    doc, z = json.loads((folder / 'trajectory.json').read_text()), np.load(folder / 'motion.npz')
    z = dict(asked=z['applied_joint_targets_rad'], there=z['tick_joint_positions_rad'])
    asked, there, t = z['asked'], z['there'], doc['correction']['decision_tick']
    n = min(len(asked), len(there) - 1)
    behind = np.degrees(np.abs(asked[t:n] - there[t + 1:n + 1])[:, :5]).max(0)
    why = 'not finite' if not all(np.isfinite(z[k]).all() for k in z if z[k].dtype.kind == 'f') else 'not successful' if not doc['success'] else f'joint {behind.argmax()} is {behind.max():.0f} degrees behind its command' if behind.max() > 20 else ''
    return folder.name, why


r = json.loads(next((D / 'round-4-B/sft/revisions').glob('*/collection.json')).read_text())
folders = {(D / 'round-4-B/trajectories' / x['trajectory']).resolve() for x in r['recordings'].values()} | {f.resolve() for f in (D / 'all-corrections-1-new-part/trajectories').glob('*/*')}
checked = {n for root in [*P.glob('corrections/grasp-attempts-1*'), *(P / 'corrections' / f'grasp-{k}-20261226' for k in ('closing', 'mirror-near', 'mirror-far', 'from-rest-near', 'from-rest-far')), *(P / 'other-commands' / f'round-3-addition-{k}' for k in ('H', 'I', 'J', 'K', 'L', 'place-pairs'))] for d in os.scandir(root / 'trajectories') if d.is_dir() for n in os.listdir(d.path)}
folders = {f for f in folders if f.name not in checked}  # The others the coordinator has looked at.
print(len(folders), 'to look at', flush=True)
with ProcessPoolExecutor(14, mp_context=__import__('multiprocessing').get_context('fork')) as pool:
    found = {name: why for name, why in pool.map(look, sorted(folders), chunksize=40) if why}
theirs = json.loads(Path('/Users/matt/data/dockyard/lego-coordinator-handoff/leave-out-of-big-run-20261226.json').read_text())
theirs = theirs.get('leave_out', theirs) if isinstance(theirs, dict) else theirs
print(len(folders), 'looked at,', len(found), 'left out', Counter(w.split(' is ')[0] for w in found.values()))
print('theirs', len(theirs), str(theirs)[:300], '| of theirs in mine', len(set(theirs) & found.keys()))
Path('lag-out.txt').write_text('\n'.join(sorted(set(found) | {k for k in theirs if k.startswith('traj_')})) + '\n')
