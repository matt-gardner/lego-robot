"""The last 92 states of practice-1: released by 21f1f7ff (Dec 30 15:3xZ) and before by 05e6eddd (14:0xZ, all 117). Every file by its full path, listed in deleted-1230.txt. usage: clean_1530.py [go]"""
import os
from pathlib import Path
import sys

files = sorted((Path(os.environ['LEGO_PLANNER']) / 'other-commands/practice-1/attempts/states').glob('*.states'))
assert len(files) == 92, len(files)
print(len(files), 'states,', round(sum(f.stat().st_size for f in files) / 1e9, 1), 'GB')
if sys.argv[1:] == ['go']:
    with open(Path(__file__).parent / 'deleted-1230.txt', 'a') as log:
        for f in files:
            f.unlink()
            log.write(f'deleted {f}\n')
    print('deleted')
