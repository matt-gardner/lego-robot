"""The curve on both sides of the border (262ce8a1, Jan 1 07:15Z): tasks from loop-places-009 on come partly from other piles and robot positions. usage: border.py     every counted window of 45, places before and after the border and the far tasks apart"""
from collections import defaultdict
import json
from pathlib import Path
import re

from play_groups import group_of

total = defaultdict(lambda: [0, 0])
for folder in sorted(Path('/tmp').glob('a294-window-*-*'), key=lambda f: tuple(map(int, f.name.split('-')[2:]))):
    run, window = folder.name.split('-')[2:]
    if int(run) < 1798776767:
        continue
    by = defaultdict(lambda: [0, 0])
    for r in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()):
        name = re.match(r'loop-places-(\d+)-', r['start'])
        side = {'piece': 'PIECE at 28 cm or more', 'far': 'GOAL far'}[group_of(r)] if group_of(r) in ('piece', 'far') else 'other' if not name else 'places from 009 on' if int(name[1]) >= 9 else 'places up to 008'
        for of in (by[side], total[side]):
            of[0] += bool(r['success'])
            of[1] += 1
    print(run, 'window', window, {k: '%d of %d' % tuple(v) for k, v in sorted(by.items())})
print('together', {k: '%d of %d' % tuple(v) for k, v in sorted(total.items())})
