"""The motion and decisions of the loop's old plays (Matt, Jan 1 18:02Z; coordinator: plays of finished rounds go). attempts.jsonl stays whole, so every count can still be made; the planners read plays of the last 45 minutes only, the draw reads none.
Rounds 1 to LAST go. usage: clean_plays.py LAST [go]"""
import json
from pathlib import Path
import sys
import time

from clean_go import LOG
from folder_sizes import busy
from link_map import ROOT

PLAYS = Path(ROOT) / 'planner/loop/plays'


def main(last, go):
    rows = [json.loads(line) for line in (PLAYS / 'attempts.jsonl').read_text().splitlines()]
    old = [r for r in rows if 0 < r['round'] <= last]
    files = [f for r in old for f in (PLAYS / 'motion' / f"{r['attempt']}.npz", PLAYS / 'decisions' / f"{r['attempt']}.npz") if f.exists()]
    assert all(time.time() - r['played_at'] > 6 * 3600 for r in old), 'too new'
    gb = sum(f.stat().st_size for f in files) / 2 ** 30
    print(len(old), 'plays of rounds 1 to', last, '|', len(files), 'files', round(gb, 1), 'GB | stay:', len(rows) - len(old), 'plays')
    if go:
        for k, file in enumerate(files):
            if k % 20 == 0:
                while busy():
                    time.sleep(5)
                time.sleep(.2)
            file.unlink()
        with LOG.open('a') as log:
            log.write(f"{time.strftime('%FT%TZ', time.gmtime())}\ta2941810\t{gb:.2f} GB\t{PLAYS}/motion and decisions of rounds 1-{last}\told plays; attempts.jsonl stays\n")
        print('OVER', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2:] == ['go'])
