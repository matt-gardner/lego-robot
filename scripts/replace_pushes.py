"""Record a new push for each listed recording, on the same pile and if possible of the same piece.

usage: replace_pushes.py DATA LIST --log FILE [--split training] [--workers 4] [--tries 4]

LIST has one ``pile_NNNN/traj_<id> TARGET PIECES SPLIT ...`` a line; lines starting with ``#`` are ignored. Only rows of
``--split`` are replaced, and never on a pile reserved for validation or evaluation. The piece is tried ``--tries``
times in random directions, then any other piece of the pile as often. Every attempt is a line in the log and names
the recording it ``replaces``; a second run with the same log goes on where the first stopped. Nothing is deleted.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
from pathlib import Path
import sys
import time

import collect_trajectories as collector
import numpy as np

from so101.pile_state import load_pile


def wanted(text, split):
    """``[(recording, target)]`` of the rows of ``split``."""
    rows = [line.split() for line in text.splitlines() if line.strip() and not line.startswith('#')]
    return [(row[0], int(row[1])) for row in rows if row[3] == split]


def progress(rows):
    """Recordings already replaced, and the attempts made for each of the others."""
    done, tried = {row['replaces'] for row in rows if row.get('success')}, {}
    for row in rows:
        tried[row['replaces']] = tried.get(row['replaces'], 0) + 1
    return done, tried


def one(data, name, target, attempt, tries):
    """One attempt at replacing ``name``; the same recording and attempt number always give the same plan."""
    pile = name.split('/')[0]
    rng = np.random.default_rng([int(pile.split('_')[1]), target, attempt])
    cell = [int(rng.integers(collector.DIRECTIONS)), int(rng.integers(collector.DISTANCES))]
    count = len(load_pile(data / 'piles' / pile).poses)
    others = set(range(count)) - {target} if attempt < tries else {target}
    row = collector.guarded(data, data, pile, 'push', cell, others, int(rng.integers(2 ** 31)))
    return dict(row, replaces=name, same_piece=attempt < tries, attempt=attempt, finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('list', type=Path)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--split', default='training')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--tries', type=int, default=4)
    args = parser.parse_args()
    reserved = collector.reserved_piles(args.data)[0]
    todo = [row for row in wanted(args.list.read_text(), args.split) if row[0].split('/')[0] not in reserved]
    done, tried = progress([json.loads(line) for line in args.log.read_text().splitlines()] if args.log.exists() else [])
    queue = [(name, target, tried.get(name, 0)) for name, target in todo if name not in done and tried.get(name, 0) < 2 * args.tries]
    print(len(todo), 'to replace,', len(queue), 'left', flush=True)
    pending, errors = {}, 0
    with args.log.open('a') as log, ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'), max_tasks_per_child=5) as pool:
        while queue and errors < 5 or pending:
            while queue and errors < 5 and len(pending) < args.workers:
                job = queue.pop(0)
                pending[pool.submit(one, args.data, *job, args.tries)] = job
            for future in wait(pending, return_when=FIRST_COMPLETED).done:
                (name, target, attempt), row = pending.pop(future), future.result()
                errors = errors + 1 if 'error' in row else 0  # Five in a row means something is broken.
                log.write(json.dumps(row) + '\n')
                log.flush()
                if not row.get('success') and attempt + 1 < 2 * args.tries:
                    queue.append((name, target, attempt + 1))  # Behind the others, so that a hard piece holds nothing up.
    print('ended', 'after five errors in a row' if errors >= 5 else '')
    return errors >= 5


if __name__ == '__main__':
    sys.exit(main())
