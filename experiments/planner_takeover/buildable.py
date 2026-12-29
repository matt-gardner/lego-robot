"""Which answers of published or joined scenes the training build would refuse, by its own functions. usage: buildable.py DATA SCENES.json [OUT.json]      BUILD=folder of the build's code (default /tmp/planner/build-check-code)

A scene is compared as the build does it: every recording with the first of its scene, in the order of the folder. OUT gets the scenes without what is refused; scenes without a stay or without a turn go.
"""
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

from so101.trajectory_data import load_trajectory

BUILD = Path(os.environ.get('BUILD', '/tmp/planner/build-check-code'))
spec = importlib.util.spec_from_file_location('build_corrections', BUILD / 'src/so101/corrections.py')
build = importlib.util.module_from_spec(spec)


def moves(trajectory):
    frame, target = build.decision_frame(trajectory), trajectory.command['target_index']
    poses = trajectory['body_poses_xyz_wxyz'][:frame + 1, target]
    return float(np.abs(poses - poses[:1]).max())


def main():
    sys.path.insert(0, str(BUILD / 'src'))
    spec.loader.exec_module(build)
    data, doc = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    kept, refused = [], Counter()
    for scene in doc['scenes']:
        rows = sorted(scene['recordings'], key=lambda row: Path(row['folder']).name)
        read = [load_trajectory(Path(row['folder']), piles=data / 'piles', robots=data / 'robot') for row in rows]
        still = [row['id'] for row, one in zip(rows, read) if moves(one) <= build.STAYS]
        reasons = [(build.hand_difference if 'turned_hand' in one.doc['correction'] else build.turned_difference)(read[0], one) for one in read]
        for row, one, reason in zip(rows, read, reasons):
            if reason:
                refused[reason] += 1
                print(scene['scene'], 'stay' if row['stay'] else 'turn', reason, f'{moves(one) * 1e3:.2f} mm or thousandths')
        good = [row for row, reason in zip(rows, reasons) if not reason and row['id'] in still]
        if any(row['stay'] for row in good) and any(not row['stay'] for row in good):
            kept.append(dict(scene, recordings=good))
    print(len(doc['scenes']), 'scenes with', sum(len(scene['recordings']) for scene in doc['scenes']), 'answers; refused', dict(refused), ';', len(kept), 'scenes with', sum(len(scene['recordings']) for scene in kept), 'answers stay')
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(dict(doc, scenes=kept)))


if __name__ == '__main__':
    main()
