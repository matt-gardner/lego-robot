"""Counts of tilted grasps from tilts.py. usage: tilt_table.py TILTS.jsonl POPULATION.txt ALLOWED_PILES.txt DATA OUT.json     POPULATION: set, command, recording id, pile/trajectory per line

OUT gets every grasp of an allowed pile at 10 to 45 degrees that is not in the population, once per recording."""
from collections import Counter
import json
from pathlib import Path
import sys

tilts, population, allowed, data, out = map(Path, sys.argv[1:])
rows = {}
for row in map(json.loads, tilts.open()):
    if 'error' not in row and row['closings']:
        rows.setdefault(row['id'], row)
taught = {line.split()[2]: line.split()[:2] for line in population.open() if line[0] != '#'}
allowed = set(allowed.read_text().split())
sizes = {}


def size(pile):
    if pile not in sizes:
        sizes[pile] = len(json.loads((data / 'piles' / pile / 'pile.json').read_text())['plan'])
    return '80+' if sizes[pile] >= 80 else '40-79' if sizes[pile] >= 40 else 'under 40'


BANDS = (0, 10, 20, 30, 45, 91)
band = lambda tilt: next(f'{a}-{b}' for a, b in zip(BANDS, BANDS[1:]) if tilt < b)


def table(name, some):
    total = len(some)
    print(f'{name}: {total} grasps')
    for part in ('under 40', '40-79', '80+'):
        those = [row for row in some if size(row['pile']) == part]
        counts, piles = Counter(band(row['tilt_deg']) for row in those), {}
        for row in those:
            piles.setdefault(band(row['tilt_deg']), set()).add(row['pile'])
        print(f'  {part:9}', '  '.join(f'{key} deg: {counts[key]} ({100 * counts[key] / max(1, len(those)):.0f}%, {len(piles.get(key, ()))} piles)' for key in (f'{a}-{b}' for a, b in zip(BANDS, BANDS[1:]))))


print(len(rows), 'recordings with a closing;', len(set(taught) & set(rows)), 'of', len(taught), 'taught ones among them;', len([key for key, words in taught.items() if words[1] == 'grasp' and key not in rows]), 'taught grasps without a tilt')
for kind in ('ordinary', 'corrections'):
    table(f'taught, {kind}, grasp', [row for key, row in rows.items() if key in taught and taught[key][0] == kind and taught[key][1] == 'grasp'])
free = [row for key, row in rows.items() if key not in taught and row['pile'] in allowed and row['success'] and row['command'] not in ('view', 'push')]
table('not taught, allowed piles, successful', free)
more = [dict(row, size=size(row['pile'])) for row in free if 10 <= row['tilt_deg'] <= 45]
print('by place', Counter((row['folder'].split('/trajectories/')[0].replace('/mnt/data/lego-planner-takeover/', ''), row['command']) for row in more).most_common(60))
out.write_text(json.dumps(more, indent=0))
