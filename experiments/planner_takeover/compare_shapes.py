"""The same states asked with the direct shape and with that of recordings. usage: compare_shapes.py OLD NEW"""
from collections import Counter
import json
from pathlib import Path
import sys

old, new = (Path(name) / 'states' for name in sys.argv[1:3])
count, same, ways, whys = {'old': Counter(), 'new': Counter()}, Counter(), {'old': Counter(), 'new': Counter()}, {'old': Counter(), 'new': Counter()}
states = Counter()
for path in sorted(new.glob('*.json')):
    if not (old / path.name).exists():
        continue
    pair = [{asked['target']: asked for state in json.loads(p.read_text()) for asked in state.get('asked', ())} for p in (old / path.name, path)]
    for name, asked in zip(('old', 'new'), pair):
        good = sum('saved' in a for a in asked.values())
        states[name, 'groups' if good > 1 else 'no group'] += 1
        for a in asked.values():
            count[name]['worked' if a['success'] else 'out of time' if 'too slow' in (a['why'] or '') else 'no plan' if (a['why'] or '').startswith('no plan') else 'failed in the engine'] += 1
            ways[name][a['kind'], a['success']] += 1
            if not a['success']:
                whys[name][a['why']] += 1
            elif 'saved' not in a:
                whys[name]['worked but left out: ' + str(a.get('left_out'))] += 1
    for target in pair[0].keys() & pair[1].keys():
        same[pair[0][target]['success'], pair[1][target]['success']] += 1
print(dict(states))
for name in count:
    print(name, dict(count[name]), '\n   ', dict(ways[name]), '\n   ', whys[name].most_common(9))
print('same state and piece, (direct worked, as recorded worked):', dict(same))
