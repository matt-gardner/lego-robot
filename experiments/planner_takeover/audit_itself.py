"""Does an ordered way lead through the arm itself? usage: audit_itself.py FOLLOW.json [--every 25]

Takes the corrections of audit_follow.py in which a joint stood still more than 10 degrees behind its order, and as many others for comparison.
"""
import json
from pathlib import Path
import sys

import numpy as np

import place_error

rows = [row for row in json.loads(Path(sys.argv[1]).read_text()) if not row.get('unmeasured') and not row['set'].startswith('ordinary')]
standing = [row for row in rows if row['blocked'] and max(row['worst']) > 10]
others = [row for row in rows if max(row['worst']) < 5]
others = [others[k] for k in np.random.default_rng(1).permutation(len(others))[:60]]
place_error.begin(Path('/mnt/data/lego-planner-takeover/data'))
arm = place_error.ARM
for words, some in (('standing', standing), ('others', others)):
    clear = []
    for row in some:
        folder = Path(row['folder'])
        tick = json.loads((folder / 'trajectory.json').read_text())['correction']['decision_tick']
        with np.load(folder / 'motion.npz') as file:
            clear.append(arm.passes_itself(file['requested_joint_targets_rad'][tick::25].astype(float)))
        if words == 'standing':
            print(row['set'], folder.parent.name, folder.name[:12], row['joint'], max(row['worst']), 'clear' if clear[-1] else 'THROUGH ITSELF')
    print(words, len(some), 'through itself', len(some) - sum(clear), flush=True)
