"""Kept states of finished cycles of an RL run, once 21f1f7ff has released them (its messages, Dec 30). Every file by its full path, listed in deleted-1230.txt. usage: clean_cycles.py RUN FIRST LAST [go]      e.g. clean_cycles.py rl-test-1 1 3 go"""
import os
from pathlib import Path
import sys

run, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
files = [f for f in sorted((Path(os.environ['LEGO_ROOT']) / 'outputs' / run / 'attempts/states').glob('u*.states')) if first <= int(f.name[1:].split('-')[0]) <= last]
print(run, 'cycles', first, 'to', last, len(files), 'states,', round(sum(f.stat().st_size for f in files) / 1e9, 1), 'GB')
if sys.argv[4:] == ['go']:
    with open(Path(__file__).parent / 'deleted-1230.txt', 'a') as log:
        for f in files:
            f.unlink()
            log.write(f'deleted {f}\n')
    print('deleted')
