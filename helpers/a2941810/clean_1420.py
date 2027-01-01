"""States of practice-2 released by 05e6eddd (Dec 30 14:1xZ): the failed pushes and the places that failed after the lift. The 19 places that never lifted the piece stay for 21f1f7ff. Every file by its full path, listed in deleted-1230.txt. usage: clean_1420.py [go]"""
import json
import os
from pathlib import Path
import sys

A = Path(os.environ['LEGO_PLANNER']) / 'other-commands/practice-2/attempts'
rows = {row['attempt']: row for row in map(json.loads, (A / 'attempts.jsonl').read_text().splitlines())}
found = sorted((A / 'states').glob('*.states'))
stays = {f for f in found if rows[f.stem]['command'] == 'place' and rows[f.stem]['outcome']['furthest'] != 'lifted the piece'}
files = [f for f in found if f not in stays]
assert (len(files), len(stays)) == (41, 19), (len(files), len(stays))
print(len(files), 'states,', round(sum(f.stat().st_size for f in files) / 1e9, 1), 'GB')
if sys.argv[1:] == ['go']:
    with open(Path(__file__).parent / 'deleted-1230.txt', 'a') as log:
        for f in files:
            f.unlink()
            log.write(f'deleted {f}\n')
    print('deleted')
