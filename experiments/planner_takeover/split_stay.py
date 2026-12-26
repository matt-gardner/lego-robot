"""Splits the turned scenes of a turn_data.py run by whether one of their lies asks for nearly no turn. usage: split_stay.py OUT  -> OUT/with-stay, OUT/without-stay (links)

A scene counts with at least two answers that work; "nearly no turn" is under 10 degrees.
"""
import json
import os
from pathlib import Path
import shutil
import sys

out = Path(sys.argv[1]).resolve()
counts = {}
for name in ('with-stay', 'without-stay'):
    shutil.rmtree(out / name, ignore_errors=True)
for path in sorted((out / 'states').glob('*.json')):
    works = [row for row in json.loads(path.read_text())['rows'] if row['result'] == 'works']
    if len(works) < 2:
        continue
    name = 'with-stay' if min(abs(row['turns_deg']) for row in works) < 10 else 'without-stay'
    for row in works:
        saved = Path(row['saved'])
        folder = out / 'all/trajectories' / saved.parent.name / saved.name
        place = out / name / 'trajectories' / folder.parent.name
        place.mkdir(parents=True, exist_ok=True)
        os.symlink(folder, place / folder.name)
    scenes, answers = counts.get(name, (0, 0))
    counts[name] = scenes + 1, answers + len(works)
print({name: f'{scenes} scenes, {answers} recordings' for name, (scenes, answers) in counts.items()})
