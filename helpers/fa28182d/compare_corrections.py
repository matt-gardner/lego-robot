"""compare_corrections.py OUT OTHER_OUT: whether two runs of repeat_corrections.sh made exactly the same joint orders. Names those that did not."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np


def orders(work):
    """The joint orders of the answer in this folder, or None if there is none."""
    path = next(work.glob('trajectories/*/*/motion.npz'), None)
    if path is None:
        return None
    with np.load(path) as file:
        return file['requested_joint_targets_rad'].astype(float)


one, other = map(Path, sys.argv[1:3])
count = Counter()
for number in sorted({int(path.parent.name) for path in one.glob('*/done')} & {int(path.parent.name) for path in other.glob('*/done')}):
    a, b = orders(one / str(number)), orders(other / str(number))
    if a is None or b is None:
        verdict = 'no answer in both' if a is None and b is None else 'no answer in one'
    else:
        verdict = 'same' if a.shape == b.shape and np.array_equal(a, b) else 'different'
    count[verdict] += 1
    if verdict != 'same':
        print(number, verdict)
print(dict(count))
