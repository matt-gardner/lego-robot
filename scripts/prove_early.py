"""Prove the starts of the piles that are finished already, before the whole list is drawn. Writes the same lines as prove_starts.py, which then skips them.

usage: prove_early.py ANSWERS_DATA FINISHED_PILES EACH.jsonl PROCESSES   (from /workspace/lego-test, PYTHONPATH=src:scripts)
"""
import json
import multiprocessing
from pathlib import Path
import sys
import time

from prove_starts import proof


def one(job):
    return job[1], proof(job)


def main():
    data, piles, log, count = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    done = set()
    for line in log.read_text().splitlines() if log.exists() else ():
        try:
            done.add(json.dumps(json.loads(line)['asked'], sort_keys=True))
        except ValueError:
            continue
    starts = [start for path in sorted(piles.glob('*.json')) for start, _ in json.loads(path.read_text())]
    left = [start for start in starts if json.dumps(start, sort_keys=True) not in done]
    print(len(starts), 'starts,', len(left), 'left', flush=True)
    good = 0
    with multiprocessing.get_context('spawn').Pool(count, maxtasksperchild=8) as pool, log.open('a') as file:
        file.write('\n')
        for n, (asked, (start, why)) in enumerate(pool.imap_unordered(one, [(data, start) for start in left]), 1):
            file.write(json.dumps(dict(asked=asked, start=start, why=why)) + '\n')
            file.flush()
            good += why is None
            print(time.strftime('%H:%M:%S'), n, 'of', len(left), 'good', good, why or '', flush=True)
    print('EARLY-DONE')


if __name__ == '__main__':
    main()
