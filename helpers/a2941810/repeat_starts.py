"""practice-4 with several tries a task: each start repeated with other noise, one round of all tasks after the other, so that a stop leaves whole rounds. The 60 rows as delivered stay in STARTS-60.json. usage: repeat_starts.py FOLDER TRIES"""
import json
import os
from pathlib import Path
import sys

folder, tries = Path(os.environ['LEGO_PLANNER']) / 'other-commands' / sys.argv[1], int(sys.argv[2])
first = folder / 'STARTS-60.json'
if not first.exists():
    first.write_bytes((folder / 'STARTS.json').read_bytes())
rows = json.loads(first.read_text())
assert len({r['seed'] for r in rows}) == len({r['name'] for r in rows}) == len(rows) and all(r['number'] == 0 for r in rows)
out = [dict(r, number=k) for k in range(tries) for r in rows]
seeds = {1000 * r['seed'] + r['number'] for r in out}  # As validate.py makes the noise.
assert len(seeds) == len(out)
part = folder / 'STARTS.json.part'
part.write_text(json.dumps(out))
part.replace(folder / 'STARTS.json')
print(len(out), 'tries on', len(rows), 'tasks')
