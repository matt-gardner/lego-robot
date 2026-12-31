"""Stands in for the model on the play page: plays a recording's targets, or moves the arm a little. For tests only.

usage: fake_play_worker.py FOLDER DATA [--slow SECONDS]

FOLDER is the page's play/worker folder, of a page that no real model serves.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from so101.play.server import packed, unpacked
from so101.policy_trial import RecordedPlayer
from so101.trajectory_data import load_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--slow', type=float, default=.3)
    args = parser.parse_args()
    player, told = None, 0.

    def write(name, content):
        partial = args.folder / f'.{name}.partial'
        partial.write_bytes(content)
        os.replace(partial, args.folder / name)

    while True:
        if time.monotonic() - told > 15:
            write('status.json', json.dumps(dict(state='ready')).encode())
            told = time.monotonic()
        job = next(args.folder.glob('job-*.npz'), None)
        if job is None or (args.folder / job.name.replace('job', 'answer')).exists():
            time.sleep(.02)
            continue
        try:
            info, arrays = unpacked(job.read_bytes())
        except FileNotFoundError:
            continue
        y, x = np.mgrid[:240, :320]
        image = np.stack([x / 320 * 255, y / 240 * 255, np.full(x.shape, 90 + 60 * np.sin(info['frame'] / 9))], -1).astype(np.uint8)
        answer = dict(image_wrist=image, mask=((x - 160) ** 2 + (y - 120) ** 2 < 35 ** 2).astype(np.float32))
        if info['kind'] == 'act':
            time.sleep(args.slow)
            if info['first']:
                trajectory = load_trajectory(args.data / 'trajectories' / info['recording'])
                same = info['command'] == trajectory.command['phrase'] and info['target'] == trajectory.command['target_index']
                player = RecordedPlayer(trajectory) if same else None
            if player:
                player.observe(arrays['since_joints'])
                answer['targets'] = player.targets()[:16]
            else:
                here = arrays['previous_applied'][-1]
                goal = np.array([.4, .3, -.2, .5, 0., here[5]])
                answer['targets'] = here + (goal - here) * np.linspace(0, .15, 16)[:, None]
        write(job.name.replace('job', 'answer'), packed(dict(id=info['id'], model='fake'), answer))


if __name__ == '__main__':
    main()
