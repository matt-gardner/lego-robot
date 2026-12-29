"""DAgger answers that came the old way (turn up high, then straight down) from where the new way could be taken: which moments to ask again. usage: redo_hover.py ROUND [ROUND ...]

For each round N writes other-commands/dagger-N/before-lift-sink/ with only.txt (for own_attempts.py's ONLY) and a copy of ``chosen``, so that the ranks mean the same moments, and old.json {recording id: "ATTEMPT RANK"}.
"""
import json
from pathlib import Path
import shutil
import sys

E = Path('/mnt/data/lego-planner-takeover')
for number in sys.argv[1:]:
    results, folder = E / 'results' / f'dagger-{number}', E / 'other-commands' / f'dagger-{number}'
    used = {line.split()[0] for line in (results / 'use.txt').read_text().splitlines() if line.strip()}
    old = [row for row in map(json.loads, (results / 'rows.jsonl').read_text().splitlines()) if row['id'] in used and row['kind'] == 'as recorded' and row['start_side'] < 45 and row['start_high'] < 65]
    ranks = {}
    for path in (folder / 'before-lift/states').glob('*.json'):
        for state in json.loads(path.read_text()).get('states', ()):
            ranks[state['id']] = f"{state['policy']['attempt']} {path.stem.rsplit('-', 1)[1]}"
    found = {}
    for row in old:
        name = row['id'].split('-correction-')[1].rsplit('-', 2)[0]
        found[row['id']] = ranks[name]
    out = folder / 'before-lift-sink'
    out.mkdir(exist_ok=True)
    shutil.copytree(folder / 'before-lift/chosen', out / 'chosen', dirs_exist_ok=True)
    (out / 'only.txt').write_text(''.join(f'{line}\n' for line in sorted(set(found.values()))))
    (out / 'old.json').write_text(json.dumps(found, indent=1))
    print(number, len(found), 'answers to ask again')
