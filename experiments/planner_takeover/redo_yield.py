"""How many grasps that ran out of time worked when asked again. usage: redo_yield.py BEFORE AFTER [--least SHARE --of N]

BEFORE is a copy of a states folder, AFTER the folder now. With ``--least`` the exit code is 1 if at least N were asked again
and fewer than that share worked.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('before', type=Path)
parser.add_argument('after', type=Path)
parser.add_argument('--least', type=float)
parser.add_argument('--of', type=int, default=30)
args = parser.parse_args()
slow = lambda asked: not asked['success'] and 'too slow' in (asked['why'] or '')
read = lambda path: {(state['id'], asked['target']): asked for state in json.loads(path.read_text()) for asked in state.get('asked', ())}
now = Counter()
for path in args.before.glob('*.json'):
    fresh = args.after / path.name
    if fresh.read_bytes() == path.read_bytes():
        continue  # Not asked again yet.
    after = read(fresh)
    for key, asked in read(path).items():
        if slow(asked):
            new = after.get(key)
            now['not asked' if new is None else 'worked' if new['success'] else 'time again' if slow(new) else 'failed'] += 1
done = sum(now[key] for key in ('worked', 'time again', 'failed'))
print(dict(now), f"{now['worked']} of {done} worked" if done else 'none yet')
sys.exit(args.least is not None and done >= args.of and now['worked'] < args.least * done)
