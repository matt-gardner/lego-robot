"""Stands in for the model on the play page: plays a recording's targets, or moves the arm a little. For tests only.

usage: fake_play_worker.py URL TOKEN-FILE DATA [--slow SECONDS]
"""
import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import numpy as np

from so101.play.server import packed, unpacked
from so101.policy_trial import RecordedPlayer
from so101.trajectory_data import load_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('url')
    parser.add_argument('token', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--slow', type=float, default=.3)
    parser.add_argument('--save', type=Path, help='keep the first request that asks for a motion here')
    args = parser.parse_args()
    token, player = args.token.read_text().strip(), None

    def call(path, body=None, kind='application/octet-stream'):
        request = urllib.request.Request(f'{args.url}/worker/{path}', body, {'X-Play-Token': token, 'Content-Type': kind})
        with urllib.request.urlopen(request, timeout=40) as answer:
            return answer.read()

    call('status', json.dumps(dict(state='ready')).encode())
    while True:
        try:
            body = call('next?wait=20')
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(1)
            continue
        if not body:
            continue
        info, arrays = unpacked(body)
        if args.save and info['kind'] == 'act':
            args.save.write_bytes(body)
            args.save = None
        y, x = np.mgrid[:480, :640]
        image = np.stack([x / 640 * 255, y / 480 * 255, np.full(x.shape, 90 + 60 * np.sin(info['frame'] / 9))], -1).astype(np.uint8)
        answer = dict(image_wrist=image, mask=((x - 320) ** 2 + (y - 240) ** 2 < 70 ** 2).astype(np.float32))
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
        call('answer', packed(dict(id=info['id'], model='fake'), answer))


if __name__ == '__main__':
    main()
