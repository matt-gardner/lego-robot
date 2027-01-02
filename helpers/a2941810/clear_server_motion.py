"""The play server's leftover motion files (262ce8a1, Jan 2 12:4xZ). Gone: of grpo-2's updates 1-40, whose tries have their line in a log and whose files the trainer clears after each update anyway; and of tests where the same file (size and content) lies in the test's own folder. Everything else stays.
usage: clear_server_motion.py [really]"""
import filecmp
import json
import os
from pathlib import Path
import re
import sys
S = Path(os.environ['E']) / 'rl-24-rc6/motion'
known = {json.loads(l)['attempt'] for run in ('grpo-1', 'grpo-2') for l in (Path(os.environ['LEGO_ROOT']) / f'outputs/{run}/attempts/attempts.jsonl').open()}
copies = {f.name: f for f in (Path(os.environ['LEGO_PLANNER']) / 'other-commands').glob('*/attempts/motion/*.npz')}
gone, kept, size = [], {}, [0, 0]
for f in S.glob('*.npz'):
    u = re.match(r'u(\d+)-', f.name)
    if u:
        ok, why = int(u[1]) <= 40 and f.stem in known, 'update after 40' if int(u[1]) > 40 else 'no line'
    else:
        ok, why = f.name in copies and filecmp.cmp(f, copies[f.name], shallow=False), 'no same copy'
    size[not ok] += f.stat().st_size
    if ok:
        gone.append(f)
    else:
        kept[why] = kept.get(why, 0) + 1
print(len(gone), 'files go, %.1f GB;' % (size[0] / 1e9), 'stay', kept, '%.1f GB' % (size[1] / 1e9))
if sys.argv[1:] == ['really']:
    for f in gone:
        f.unlink()
    print('done')
