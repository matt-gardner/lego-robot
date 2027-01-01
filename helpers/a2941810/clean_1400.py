"""Clean-up asked for by the coordinator (Dec 30 13:5xZ). Every file by its full path, listed in deleted-1230.txt. usage: clean_1400.py night|measure-1|measure-2|measure-3 [go]
night: weights of night-1 but the means of 900, 1200, 1500 and 2400, and state-previous.pt; state.pt stays.  measure-N: kept states of rl-measure-N but the first two failed tries of each task."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT, P, what, go = Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER']), sys.argv[1], sys.argv[2:] == ['go']
if what == 'night':
    O = ROOT / 'outputs/night-1'
    stay = {f'weights-{n}-mean' for n in (900, 1200, 1500, 2400)}
    assert (O / 'state.pt').stat().st_size > 1e9 and all((O / name / 'model.pt').stat().st_size > 1e9 for name in stay)
    files = [f for d in sorted(O.glob('weights-*')) if d.name not in stay for f in sorted(d.rglob('*')) if f.is_file()] + [O / 'state-previous.pt']
    kept = [f for name in stay for f in (O / name).iterdir()]
else:
    A = P / 'other-commands' / f'rl-{what}' / 'attempts'
    assert (A / 'CLOSED').exists()
    rows, count, wanted = [json.loads(line) for line in (A / 'attempts.jsonl').read_text().splitlines()], Counter(), set()
    for row in rows:
        if not row['success'] and count[row['start']] < 2:
            count[row['start']] += 1
            wanted.add(row['attempt'])
    found = sorted((A / 'states').glob('*.states'))
    assert {f.stem for f in found} <= {row['attempt'] for row in rows}, 'unknown names'
    files, kept = [f for f in found if f.stem not in wanted], [f for f in found if f.stem in wanted]
size = lambda some: round(sum(f.stat().st_size for f in some) / 1e9, 1)
print(what, 'deletes', len(files), 'files,', size(files), 'GB | keeps', len(kept), 'files,', size(kept), 'GB')
if go:
    with open(Path(__file__).parent / 'deleted-1230.txt', 'a') as log:
        for f in files:
            f.unlink()
            log.write(f'deleted {f}\n')
    print('deleted')
