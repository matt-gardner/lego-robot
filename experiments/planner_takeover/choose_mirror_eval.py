"""Chooses the scenes of the mirror evaluation set: every near one, and as many farther ones, a pile at a time. usage: choose_mirror_eval.py WORK OUT

Only scenes with a lie that needs under 10 degrees and at least one that needs over 10. Farther ones: 20 to 100 mm, piles in random order (seed 1), first one of another free piece, then the recording's own.
"""
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

work, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])


def scenes(run):
    found = {}
    for path in sorted((work / run / 'states').glob('*.json')):
        job = json.loads(path.read_text())
        works = [row for row in job['rows'] if row['result'] == 'works']
        turns = [abs(row['turns_deg']) for row in works]
        if len(works) > 1 and min(turns) < 10 < max(turns) and job['from_piece_mm'] <= 100:
            found.setdefault(job['recording'].split('/')[0], []).append((job, works))
    return found


near, rng = [scene for some in scenes('turn-eval-near').values() for scene in some], np.random.default_rng(1)
sources = [{pile: [some[k] for k in rng.permutation(len(some))] for pile, some in scenes(run).items()} for run in ('turn-eval-wide', 'turn-eval-far')]
piles, far = sorted(set().union(*sources)), []
piles = [piles[k] for k in rng.permutation(len(piles))]
while len(far) < len(near):
    before = len(far)
    for source in sources:
        for pile in piles:
            if source.get(pile) and len(far) < len(near):
                far.append(source[pile].pop())
    if len(far) == before:
        break
shutil.rmtree(out, ignore_errors=True)
rows = []
for part, some in (('near', near), ('far', far)):
    for job, works in some:
        for row in works:
            saved = Path(row['saved'])
            folder = work / saved if not saved.is_absolute() else saved
            place = out / 'trajectories' / folder.parent.name
            place.mkdir(parents=True, exist_ok=True)
            os.symlink(folder, place / folder.name)
            rows.append(dict(id=folder.name, scene=job['name'], pile=folder.parent.name, part=part, hand=job['kind'], hand_mm=job['from_piece_mm'], measured_to='own grasp' if 'W35' not in job['name'] else 'middle of the piece', piece=job['target'],
                             near_square=row['square'], needs_deg=row['least_deg'], planner_turns_deg=row['turns_deg'], after_half_s=row['after_half_s'], after_one_s=row['after_one_s'], closes_after_s=row['closes_after_s'], stay=abs(row['turns_deg']) < 10))
(out / 'scenes.json').write_text(json.dumps(rows, indent=1))
print(len(near), 'near on', len({job['recording'].split('/')[0] for job, _ in near}), 'piles;', len(far), 'far on', len({job['recording'].split('/')[0] for job, _ in far}), 'piles;', len(rows), 'recordings,', sum(row['stay'] for row in rows), 'to stay,', len({row['pile'] for row in rows}), 'piles in all')
