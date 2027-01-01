"""The play page as a process of its own, started and watched by deploy/studio/serve.py.

usage: python -m so101.play WORKSPACE [--port 8091]

WORKSPACE is the shared folder that holds ``data``, which is only read, and ``play``, the only place written to:
``play/prepared`` comes from scripts/prepare_play.py, ``play/plays`` keeps attempts, and ``play/worker`` is the way to
the process with the model, see so101.play.folder. It listens on this machine only; whoever forwards to it decides who
may come in.
"""
import argparse
from pathlib import Path

from so101.play.folder import FolderBridge
from so101.play.piles import Piles
from so101.play.server import Physics, Play, make_server


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('--port', type=int, default=8091)
    parser.add_argument('--outbox', type=Path, help='leave a message here for each simulation that ends, see so101.play.notices')
    args = parser.parse_args()
    home, data = args.workspace / 'play', args.workspace / 'data'
    for name in ('plays', 'worker'):
        (home / name).mkdir(exist_ok=True)
    piles = Piles(data, home / 'prepared/index.json')
    play = Play(piles, home / 'plays', home / 'prepared/robot.bin', Physics(piles.robot, data / 'engine'), args.outbox)
    FolderBridge(play.worker, home / 'worker').start()
    server = make_server(play, port=args.port)
    print(f'play page on 127.0.0.1:{args.port}, {len(piles.rows())} piles', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
