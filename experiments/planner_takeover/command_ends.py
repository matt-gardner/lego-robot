"""Where the arm stands when a command is over and nobody drives it home: joints on training piles, by command. usage: command_ends.py DATA OUT.json [--each 250]

A grasp ends with the piece in the air (after a drop the hand is empty there), a view where it looked. Places and pushes of recordings go up and home afterwards, which a model does not: taken is a moment from letting go,
or from the end of the last stroke, up to half way up.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_trajectories import reserved_piles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--each', type=int, default=250)
    args = parser.parse_args()
    names, hashes = reserved_piles(args.data)
    paths, rng = sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')), np.random.default_rng(4)
    found = dict(grasp=[], place=[], push=[], view=[])
    for i in rng.permutation(len(paths)):
        if all(len(rows) >= args.each for rows in found.values()):
            break
        doc = json.loads(paths[i].read_bytes())
        rows = found.get(doc['command']['phrase'])
        if rows is None or len(rows) >= args.each or not doc['success'] or doc['sft_exclusion'] or doc['pile_id'] in names or doc['pile_sha256'] in hashes:
            continue
        with np.load(paths[i].with_name('motion.npz')) as motion:
            phases, joints = motion['tick_phase'], motion['tick_joint_positions_rad'].astype(float)
        tick = len(joints) - 1
        if doc['command']['phrase'] in ('place', 'push'):
            up = np.flatnonzero(phases == 'retract')
            if not len(up):
                continue
            begin = up[np.flatnonzero(np.r_[True, np.diff(up) > 1])[-1]]  # The last one.
            tick = int(begin + rng.uniform(0, .5) * (up[-1] - begin))
        rows.append(joints[tick].round(5).tolist())
    args.out.write_text(json.dumps(found))
    for name, rows in found.items():
        q = np.degrees(np.array(rows))
        print(name, len(rows), 'joints, degrees, 10/50/90%:', [np.percentile(q[:, k], [10, 50, 90]).round().astype(int).tolist() for k in range(6)])


if __name__ == '__main__':
    main()
