"""wayin_lists.py PILES.txt PIECES.json   Piles that are never taught, and [pile, piece] that "way in" leaves alone: every piece of a loop task, and those with 3 or more lessons in both lists (4 is the most)."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, '/tmp/audit')
import barred_piles

L = Path('/mnt/data/lego-planner-takeover/loop')
Path(sys.argv[1]).write_text('\n'.join(sorted(barred_piles.never())) + '\n')
tasks = {(row['trajectory'].split('/')[0], int(row['target'])) for path in (L / 'tasks').glob('*.json') for row in json.loads(path.read_text())}
count = Counter((row['trajectory'].split('/')[0], int(row['target'])) for path in L.glob('answered*.jsonl') for row in map(json.loads, path.read_text().splitlines()) if row.get('target') is not None)
Path(sys.argv[2]).write_text(json.dumps(sorted(tasks | {piece for piece, lessons in count.items() if lessons >= 3})))
print(len(tasks), 'task pieces;', len(json.loads(Path(sys.argv[2]).read_text())), 'pieces left alone')
