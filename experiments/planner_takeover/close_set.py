"""Closes an audited set of corrections. usage: close_set.py NAME ...     results/NAME (use.txt, CLOSED), recordings in other-commands/NAME/before-lift

A recording that use.txt does not name but whose motion is that of a named one is moved to before-lift/left-out: the build of the training set keeps the first of two equal recordings, listed or not.
"""
import hashlib
from pathlib import Path
import sys

import numpy as np

E = Path('/mnt/data/lego-planner-takeover')


def motion(folder):
    with np.load(folder / 'motion.npz') as arrays:
        return hashlib.sha256(b''.join(name.encode() + arrays[name].tobytes() for name in sorted(arrays.files))).hexdigest()


def main():
    for name in sys.argv[1:]:
        results, data = E / 'results' / name, E / 'other-commands' / name / 'before-lift'
        assert not (results / 'CLOSED').exists(), f'{name} is closed already'
        marks = {line.rsplit('-', 1)[-1] for line in (results / 'use.txt').read_text().split()}
        folders = sorted((data / 'trajectories').glob('*/traj_*'))
        used = {path: motion(path) for path in folders if path.name[5:13] in marks}
        assert len(used) == len(marks), (len(used), len(marks))
        assert len(set(used.values())) == len(used), 'two named recordings are equal'
        twins = [path for path in folders if path not in used and motion(path) in used.values()]
        for path in twins:
            there = data / 'left-out' / path.parent.name / path.name
            there.parent.mkdir(parents=True, exist_ok=True)
            path.rename(there)
        (results / 'CLOSED').touch()
        print(name, len(used), 'in use, twins moved out:', [path.name for path in twins])


if __name__ == '__main__':
    main()
