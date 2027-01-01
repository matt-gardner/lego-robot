"""plays_now.py FOLDER   A view of the loop's plays whose motion still exists (older rounds' motion was deleted on 1 January 2027): FOLDER/attempts.jsonl and a link to the motions, for tools that take a folder of plays."""
import json
import os
import sys
from pathlib import Path

F = Path('/mnt/data/lego-planner-takeover/loop/plays')
out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
there = {path.stem for path in (F / 'motion').glob('*.npz')}
rows = [line for line in (F / 'attempts.jsonl').read_text().splitlines() if json.loads(line)['attempt'] in there]
part = out / 'attempts.part'
part.write_text('\n'.join(rows) + '\n')
os.replace(part, out / 'attempts.jsonl')
if not (out / 'motion').is_symlink():
    (out / 'motion').symlink_to(F / 'motion')
print(len(rows), 'plays with motion')
