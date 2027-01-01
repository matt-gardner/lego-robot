"""overlap.py   Rewrites loop/tasks/also-in-lessons.jsonl: loop tasks whose piece of a pile is also in a made ("mass") lesson. a2941810 counts them apart in the success curve. Run after every publication of lessons or tasks."""
from collections import Counter
import json
from pathlib import Path

L = Path('/mnt/data/lego-planner-takeover/loop')
lessons = {}
never_drawn = {row.get('trajectory') for row in map(json.loads, (L / 'withdrawn-held.jsonl').read_text().splitlines()) if row['why'] == 'its piece is a task not played yet'}  # Withdrawn before the trainer read them (a2941810). Other withdrawn lessons may have been drawn: they count.
for name, whose in (('answered.jsonl', '21f1f7ff'), ('answered-held.jsonl', 'mine')):
    for row in map(json.loads, (L / name).read_text().splitlines()):
        if row['source'] == 'mass' and row.get('target') is not None and row['trajectory'] not in never_drawn:
            lessons.setdefault((row['trajectory'].split('/')[0], int(row['target'])), []).append((whose, row['kind']))
out = L / 'tasks/also-in-lessons.jsonl'
before = {json.loads(line)['task'] for line in out.read_text().splitlines()} if out.exists() else set()
rows, tasks = [], 0
for path in sorted((L / 'tasks').glob('*.json')):
    for task in json.loads(path.read_text()):
        tasks += 1
        pile = task['trajectory'].split('/')[0]
        if found := lessons.get((pile, int(task['target']))):
            rows.append(dict(task=task['name'], file=path.name, pile=pile, target=task['target'], lessons=len(found), whose=sorted({who for who, _ in found}), kinds=sorted({kind for _, kind in found})))
part = out.with_suffix('.part')
part.write_text(''.join(json.dumps(row) + '\n' for row in rows))
part.rename(out)
print(len(rows), 'of', tasks, 'tasks;', len({row['task'] for row in rows} - before), 'new;', dict(Counter(row['file'] for row in rows)))
