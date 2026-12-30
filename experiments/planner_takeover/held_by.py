"""What touches the hand while it is held up, in the failed tries of rl-loop sets. usage: held_by.py SET ..."""
import collections, json, sys
from pathlib import Path
import numpy as np
import new_starts, practice_pick as pick
E = Path('/mnt/data/lego-planner-takeover'); arm = new_starts.begin(E / 'data'); total = collections.Counter(); parts = collections.Counter(); tasks = collections.defaultdict(set)
for name in sys.argv[1:]:
    folder = E / 'other-commands' / name; known = json.loads((folder / 'stays.json').read_text())
    for line in map(json.loads, (folder / 'attempts/attempts.jsonl').read_text().rpartition('\n')[0].splitlines()):
        if not known.get(line['attempt'], {}).get('stuck'):
            continue
        found = pick.look(arm, folder / 'attempts', line); start, stop = found['ticks']; rows = line['outcome']['touches']['rows']; seen = collections.Counter(); jaws = collections.Counter(); n = 0
        for tick in range(start, stop + 1, 5):
            touched = pick.last(rows, tick); n += 1
            seen.update({'told piece' if piece == line['target'] else 'neighbour' if piece >= 0 else 'table or arm' for _, piece, *_ in touched}); jaws.update({link for link, piece, *_ in touched})
        shares = {key: round(value / n, 2) for key, value in seen.items()}; most = max(shares, key=shares.get)
        total[most] += 1; parts[max(jaws, key=jaws.get)] += 1; tasks[most].add(line['start'])
        print(line['attempt'], line['start'], line['pieces'], f"{found['stay_s']:.1f} s", 'order', found['under_mm'], 'mm under', shares, dict(jaws))
print(total, 'hand part', parts, {key: len(value) for key, value in tasks.items()}, 'tasks')
