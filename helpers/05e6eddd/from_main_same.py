"""from_main_same.py WORK   Whether the answers of a trial of loop_worker.py in WORK (``--dry --work WORK``) give the arm the same orders, tick by tick, as the worker's own ones in loop-held-work."""
import json
import sys
from pathlib import Path

import numpy as np

OWN = Path('/mnt/data/lego-planner-takeover/other-commands/loop-held-work')
for path in sorted(Path(sys.argv[1]).glob('*/*/trajectories/*/*/motion.npz')):
    attempt, number = path.relative_to(sys.argv[1]).parts[:2]
    for own in (OWN / attempt / number).glob('trajectories/*/*/motion.npz'):
        with np.load(path) as new, np.load(own) as old:
            a, b = new['requested_joint_targets_rad'], old['requested_joint_targets_rad']
        print(attempt, number, len(a), len(b), 'SAME' if a.shape == b.shape and np.array_equal(a, b) else 'OTHER')
