"""Pieces that the loop's task lists order, written like an earlier run of stand_mass.py, for its --used: no lesson is made in advance for what is to be played."""
import glob, json
from collections import defaultdict
from pathlib import Path
E = Path('/mnt/data/lego-planner-takeover'); out = E / 'work/loop-tasks-used/states'; out.mkdir(parents=True, exist_ok=True)
pieces = defaultdict(set)
for path in glob.glob(str(E / 'loop/tasks/*.json')):
    for row in json.loads(Path(path).read_text()):
        pieces[row['trajectory'].split('/')[0]].add(int(row['target']))
for pile, some in pieces.items():
    (out / f'{pile}-tasks.json').write_text(json.dumps(dict(pile=pile, seconds=0, rows=[dict(piece=p, saved='task') for p in sorted(some)])))
print(len(pieces), 'piles', sum(map(len, pieces.values())), 'pieces')
