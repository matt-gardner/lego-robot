"""The kept states of rl-sft-1 and rl-sft-2: asked for by the coordinator (Dec 30 13:5xZ), released by 05e6eddd (all) and 21f1f7ff (17 + 34). Every file by its full path, listed in deleted-1230.txt. usage: clean_1410.py [go]"""
import os
from pathlib import Path
import sys

O = Path(os.environ['LEGO_ROOT']) / 'outputs'
files = [f for run, n in (('rl-sft-1', 17), ('rl-sft-2', 34)) for f in (lambda found: found if len(found) == n else sys.exit(f'{run}: {len(found)} states, not {n}'))(sorted((O / run / 'attempts/states').glob('*.states')))]
print(len(files), 'states,', round(sum(f.stat().st_size for f in files) / 1e9, 1), 'GB')
if sys.argv[1:] == ['go']:
    with open(Path(__file__).parent / 'deleted-1230.txt', 'a') as log:
        for f in files:
            f.unlink()
            log.write(f'deleted {f}\n')
    print('deleted')
