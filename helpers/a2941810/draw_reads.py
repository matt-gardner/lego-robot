"""What the loop's draw, the GRPO trial and the tests read, recording by recording, resolved to where each file really lies. Read-only. usage: draw_reads.py OUT.tsv"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

from link_map import ROOT, unit

R, P = Path(ROOT) / 'data/data', Path(ROOT) / 'planner'
NAMES = (('/mnt/data/lego-planner-takeover', ROOT + '/planner'), ('/mnt/data/lego-robot', ROOT + '/data'), ('/Volumes/App Storage/lego-robot-data', ROOT + '/data'))
SOURCES = {'older lessons (round-rl52)': R / 'corrections/round-rl52/trajectories', 'turned scenes (turns-live-3)': R / 'corrections/turns-live-3/trajectories', 'RL, loop and test starts (rl-starts-1)': P / 'other-commands/rl-starts-1/data/trajectories',
           'newest answers (loop/answered)': P / 'loop/answered/trajectories', 'held sets 1': R / 'corrections/held-sets-1/trajectories', 'held sets 2': R / 'corrections/held-sets-2/trajectories', 'ordinary recordings': R / 'trajectories', 'simulator': P / 'data/trajectories'}


def real(path):
    """Where it really lies, whatever name the link uses for the drive."""
    path = str(path)
    for _ in range(8):
        found = os.path.realpath(path)
        for old, new in NAMES:
            if found.startswith(old + '/'):
                found = new + found[len(old):]
        if found == path:
            break
        path = found
    return path


def main(out):
    by, dead = defaultdict(Counter), Counter()
    for source, folder in SOURCES.items():
        if not folder.exists():
            print('ABSENT', source, folder)
            continue
        for pile in os.scandir(real(folder)):
            place = real(pile.path)
            if not os.path.isdir(place):
                continue
            for one in os.scandir(place):
                lies = real(one.path)
                if not os.path.isdir(lies):
                    continue
                for name in ('trajectory.json', 'motion.npz'):
                    file = real(f'{lies}/{name}')
                    if os.path.exists(file):
                        by[unit(file)][source] += name == 'motion.npz'
                    else:
                        dead[source] += 1
    rows = sorted(by.items(), key=lambda item: -sum(item[1].values()))
    Path(out).write_text('folder\trecordings\tread by\n' + ''.join(f"{name}\t{sum(c.values())}\t{'; '.join(f'{s}: {n}' for s, n in c.most_common())}\n" for name, c in rows))
    print('OVER', len(rows), 'folders; files missing', dict(dead))


if __name__ == '__main__':
    main(sys.argv[1])
