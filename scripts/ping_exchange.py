"""Round trip of episode messages through a folder both machines see. usage: ping_exchange.py serve|ask FOLDER [--slots 16] [--rounds 50]

Start ``serve`` on the physics side and ``ask`` on the other. Each slot is a thread that sends an observation-sized
message and waits for an answer the size of 15 frames of targets, so the time covers both directions.
"""
import argparse
from pathlib import Path
import sys
import threading
import time

import numpy as np

from so101.exchange import receive, send


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('side', choices=('serve', 'ask'))
    parser.add_argument('folder', type=Path)
    parser.add_argument('--slots', type=int, default=16)
    parser.add_argument('--rounds', type=int, default=50)
    parser.add_argument('--pause', type=float, default=.4, help='seconds each slot works between messages')
    args = parser.parse_args()
    seen = dict(joints=np.zeros((4, 6)), previous_applied=np.zeros((4, 6)), arm_poses=np.zeros((6, 7)), body_poses=np.zeros((40, 7)))
    waits = [[] for _ in range(args.slots)]

    def slot(k):
        folder = args.folder / f'slot-{k}'
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(args.rounds):
            if args.side == 'serve':
                receive(folder, f'seen-{i}', poll=.001)
                send(folder, f'targets-{i}', targets=np.zeros((16, 6)))
            else:
                time.sleep(args.pause * (.5 + np.random.random()))
                began = time.perf_counter()
                send(folder, f'seen-{i}', **seen)
                receive(folder, f'targets-{i}', poll=.001)
                waits[k].append((time.perf_counter() - began) * 1e3)

    threads = [threading.Thread(target=slot, args=(k,)) for k in range(args.slots)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if args.side == 'ask':
        every = np.concatenate(waits)
        print(f'{args.slots} slots, {len(every)} round trips: median {np.median(every):.1f} ms, 90% under {np.percentile(every, 90):.1f} ms, slowest {every.max():.1f} ms')


if __name__ == '__main__':
    sys.exit(main())
