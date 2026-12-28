"""Other pieces that come up with the grasped one after the jaws have closed. usage: lifted_along.py OUT.json NAME=SET_OR_FOLDER ... [--first N]

SET: a folder with trajectories/PILE/RECORDING. Per recording, from the closing to the end: other pieces that end ``UP`` or more above where they lay, and the greatest way of another piece. The audit's rule "moves another" looks only at the time before the closing.
"""
import json
from pathlib import Path
import sys

import numpy as np

UP = .010


def one(folder):
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz') as motion:
        phases, poses, times = motion['tick_phase'], motion['body_poses_xyz_wxyz'], motion['time_s']
    begin = doc.get('correction', {}).get('decision_tick', 0)
    closes = np.flatnonzero(phases[begin:] == 'close')
    if not len(closes):
        return None
    k = min(len(times) - 1, int(np.searchsorted(times, (begin + closes[0]) * .002)))
    target, way = doc['command']['target_index'], poses[-1, :, :3] - poses[k, :, :3]
    others = np.arange(len(way)) != target
    return dict(folder=str(folder), id=doc['recording_id'], pile=doc['pile_id'], target=int(target), rises=round(float(way[target, 2]) * 1e3, 1), along=[int(i) for i in np.flatnonzero(others & (way[:, 2] >= UP))], most_mm=round(float(np.linalg.norm(way[others], axis=1).max(initial=0.)) * 1e3, 1))


def main():
    words = sys.argv[1:]
    first = int(words[words.index('--first') + 1]) if '--first' in words else None
    names = [word for word in words[1:] if '=' in word]
    out = {}
    for item in names:
        name, _, path = item.partition('=')
        folders = sorted(path.parent for path in (Path(path) / 'trajectories').glob('*/*/trajectory.json'))
        if first and len(folders) > first:
            folders = [folders[k] for k in sorted(np.random.default_rng(1).choice(len(folders), first, replace=False))]
        rows = [row for row in map(one, folders) if row]
        out[name] = rows
        along = [row for row in rows if row['along']]
        print(f"{name}: {len(rows)} recordings, another piece comes up with it in {len(along)} ({len(along) / max(1, len(rows)):.0%}), on {len({row['pile'] for row in along})} piles; another moves over 10 mm in {np.mean([row['most_mm'] > 10 for row in rows]):.0%}")
    Path(words[0]).write_text(json.dumps(out, indent=0))


if __name__ == '__main__':
    main()
