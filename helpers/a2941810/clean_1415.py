"""Motion and decisions of the tries of rl-sft-1 and rl-sft-2: asked for by the coordinator (Dec 30 13:5xZ), released by 05e6eddd and 21f1f7ff; no set links to them. attempts.jsonl, weights and state.pt stay. Every file by its full path, listed in deleted-1230.txt. usage: clean_1415.py [go]"""
import os
from pathlib import Path
import sys

O, files = Path(os.environ['LEGO_ROOT']) / 'outputs', []
for run, count in (('rl-sft-1', 1270), ('rl-sft-2', 1750)):
    assert (O / run / 'attempts/attempts.jsonl').stat().st_size > 1e6
    for part in ('motion', 'decisions'):
        found = sorted((O / run / 'attempts' / part).glob('*.npz'))
        assert len(found) == count, (run, part, len(found))
        files += found
print(len(files), 'files,', round(sum(f.stat().st_size for f in files) / 1e9, 1), 'GB')
if sys.argv[1:] == ['go']:
    with open(Path(__file__).parent / 'deleted-1230.txt', 'a') as log:
        for f in files:
            f.unlink()
            log.write(f'deleted {f}\n')
    print('deleted')
